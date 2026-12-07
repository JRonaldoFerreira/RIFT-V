"""Consolidated Adaptive RegisterFI lifecycle, using the existing campaign engine."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from riftv.adaptive_search import GroupDomain, comparison_pool, validate_search_budget, temporal_search_pool
from riftv.adaptive_sfi import import_sfi, sha256, split_images
from riftv.adaptive_storage import atomic_write_json
from riftv.adaptive_validation import prepare_validation, validation_data, validation_exposure


def representative_faults(pool, count):
    """Keep the exploratory leader, then cover other operators/registers/bits."""
    selected = []
    for fault in pool:
        if not selected or fault.op not in {f.op for f in selected}:
            selected.append(fault)
        if len(selected) == count:
            return selected
    for fault in pool:
        if fault not in selected and (fault.reg, fault.bit // 8) not in {(f.reg, f.bit // 8) for f in selected}:
            selected.append(fault)
        if len(selected) == count:
            return selected
    return (selected + [f for f in pool if f not in selected])[:count]


def diagnostic_pair(pool):
    from riftv.adaptive_search import canonical_group
    import itertools
    return next((canonical_group(pair, "inter_operator") for pair in itertools.combinations(pool, 2)
                 if pair[0].op != pair[1].op), None)


def configure_exclusions(cfg):
    """Discover local historical validation subsets, without reading their outcomes."""
    if not cfg.adaptive.workflow.exclude_previous_validation:
        return
    target = cfg.resolve_path(cfg.adaptive.validation.subset_npz)
    paths = {cfg.resolve_path(p) for p in cfg.adaptive.validation.previously_examined_npz}
    # Validation subsets have always lived alongside the development NPZ.
    # Explicit entries in YAML cover datasets stored elsewhere.
    paths.update(cfg.subset_npz_path.parent.glob("*validation*.npz"))
    paths.discard(target)
    cfg.adaptive.validation.previously_examined_npz = [str(p.resolve()) for p in sorted(paths)]


def prepare_search_pool(cfg, pool, output):
    """Record deterministic proposals before hardware; never copy SFI scores."""
    expanded = temporal_search_pool(cfg.adaptive, pool)
    if cfg.adaptive.workflow.temporal_search_enabled:
        added = [f for f in expanded if f not in pool]
        plan = {"used_for_selection": True, "historical_sfi_preserved": True,
            "original_pool": [asdict(f) for f in pool], "added_candidates": [asdict(f) for f in added],
            "pool_size": len(expanded), "additional_singletons": len(added),
            "slot_count": cfg.adaptive.workflow.temporal_slot_count,
            "evaluation": "Every singleton uses the full frozen discovery set on current firmware, before combinations. Counts inside each method budget; cache shared across methods.",
            "seed_policy": "Compatible blocks up to max_group_size, from audited spatial seeds; no temporal outcome used to propose coordinates.",
            "namespace": "Keep (op, slot, slots, reg, bit) distinct, including nominally coincident centres. Never copy historical scores."}
        destination = Path(output) / "temporal_search_pool.json"
        if destination.exists() and json.loads(destination.read_text(encoding="utf-8")) != plan:
            raise ValueError("Frozen temporal pool changed. Use a new run directory.")
        atomic_write_json(destination, plan)
    return expanded


def experiment_plan(cfg, pool, split):
    a = cfg.adaptive
    pool = temporal_search_pool(a, pool)
    domain = GroupDomain(comparison_pool(a, pool), a.max_group_size, a.combination_domain)
    validate_search_budget(a, domain)
    budgets = {a.search_methods[0]: min(a.max_group_evaluations, domain.total),
               f"random:{a.random_seeds[0]}": min(a.max_group_evaluations, domain.total)}
    if a.exhaustive.enabled:
        if domain.total > a.exhaustive.max_group_evaluations:
            raise ValueError("Exhaustive reference exceeds its declared budget; disable it or declare a smaller common domain.")
        budgets["exhaustive"] = domain.total
    logical = sum(budgets.values())
    unique = min(domain.total, logical - (len(budgets) - 1) * len(domain.pool))
    sizes = [k for k, n in domain.counts.items() if k > 1 and n]
    extra_pairs = int(a.combination_domain == "mixed" and bool(domain.cross_blocks))
    combinations = len(budgets) * (len(sizes) + extra_pairs)
    singles = min(len(domain.pool), 1 + len(budgets) * (sum(sizes) + 2*extra_pairs))
    validation_groups = singles + combinations
    diagnostic = 4 * a.workflow.diagnostic_repetitions * min(len(pool), a.workflow.diagnostic_faults)
    if a.combination_domain == "mixed" and diagnostic_pair(pool):
        diagnostic += 2 * a.workflow.diagnostic_repetitions
    temporal = (min(len(pool), a.workflow.temporal_faults) * (a.workflow.temporal_slot_count + 1)
                * 2 * a.workflow.temporal_images_per_arm
                if a.workflow.temporal_slot_count > 1 and not a.workflow.temporal_search_enabled else 0)
    dev, val = len(split["search"]), a.validation.source_samples + a.validation.control_samples
    return {"schema": "adaptive-consolidated-v1", "source": a.source_class, "target": a.target_class,
        "domain": a.combination_domain, "temporal_slots_per_operator": sorted({f.slots for f in domain.pool}),
        "selection_policy": a.selection_policy, "temporal_search_enabled": a.workflow.temporal_search_enabled,
        "pool_size": len(domain.pool), "groups_by_cardinality": domain.counts,
        "singleton_evaluations_per_method": len(domain.pool),
        "combination_budget_per_method": max(0, a.max_group_evaluations - len(domain.pool)),
        "domain_groups": domain.total, "logical_group_budgets": budgets,
        "search_unique_groups_upper_bound": unique, "search_faulted_inferences_upper_bound": unique * dev,
        "validation_unique_groups_upper_bound": validation_groups,
        "validation_faulted_inferences_upper_bound": validation_groups * val,
        "diagnostic_faulted_inferences_per_session": diagnostic,
        "temporal_faulted_inferences_per_session_upper_bound": temporal,
        "golden_inferences_initial_passes": 2 * dev + val,
        "total_inferences_upper_bound_without_recovery": unique * dev + validation_groups * val + diagnostic + temporal + 2 * dev + val,
        "limits": "Bounds exclude interrupted attempts, new sessions, retries, recovery golden passes and firmware warmups. Shared cache reduces physical work; historical SFI is never dispatched.",
        "hil_executed": False}


def prepare_workflow(cfg, audit, pool_path=None):
    """Offline preflight before any build/flash, never run a conventional SFI."""
    from importlib.util import find_spec
    if find_spec("matplotlib") is None:
        raise RuntimeError('Final figures require matplotlib: pip install -e ".[report]"')
    configure_exclusions(cfg)
    audit = Path(audit)
    if any((audit / name).exists() for name in ("manifest.json", "checkpoint.json", "evaluation_started.json")):
        raise ValueError("Experiment already started: resume adaptive-run, or choose NEW output and validation paths before preparing again.")
    audit.mkdir(parents=True, exist_ok=True)
    split = split_images(cfg)
    pool = import_sfi(cfg, audit, split, strict=True)
    pool = prepare_search_pool(cfg, pool, audit)
    plan = experiment_plan(cfg, pool, split)
    destination = cfg.resolve_path(cfg.adaptive.validation.subset_npz)
    if not destination.exists():
        from riftv.balanced_dataset import mnist_pool
        prepare_validation(cfg, mnist_pool(cfg, pool_path))
    validation_data(cfg)
    validation_exposure(cfg, audit)
    atomic_write_json(audit / "experiment_plan.json", plan)
    return plan


def minimum_diagnostic(campaign):
    """Strict, small consistency gate; failure preserves evidence and stops selection."""
    from riftv.adaptive_diagnostics import run_diagnostic
    from riftv.adaptive_protocol import ProtocolError
    from riftv.targeted_metrics import full_application, truth
    client = campaign.client
    golden = dict(client.golden)
    images = [next(i for i in campaign.split["search"] if golden[i]["label"] == golden[i]["pred_class"]
                   and (golden[i]["label"] == campaign.cfg.adaptive.source_class) == source)
              for source in (True, False)]
    pool = campaign._workflow_pool
    root = campaign.out / "diagnostics"
    root.mkdir(exist_ok=True)
    number = len(list(root.glob("session_*"))) + 1
    output = root / f"session_{number:04d}"
    output.mkdir()
    client.diagnostic_backend = "serial" if campaign.owns_client else "injected_client"
    faults = representative_faults(pool, campaign.cfg.adaptive.workflow.diagnostic_faults)
    campaign._notify("phase_started", phase="Automatic consistency gate: representative singles and distributed pair")
    try:
        campaign._workflow_phase = "diagnostic"
        report = run_diagnostic(client, faults, images,
                                campaign.cfg.adaptive.workflow.diagnostic_repetitions, output)
        rows = [json.loads(line) for line in (output / "diagnostic_observations.jsonl").read_text(encoding="utf-8").splitlines()]
        expected = 4 * len(faults) * campaign.cfg.adaptive.workflow.diagnostic_repetitions
        if len(rows) != expected or any(r.get("status") != "ok" or not full_application(r, 1)
                or not truth(r.get("dispatched", False)) or not truth(r.get("job_ack_seen", False))
                or r.get("firmware_hash") != client.firmware_hash for r in rows):
            raise ProtocolError("Consistency gate failed: missing/invalid response, partial injection or firmware identity mismatch.")
        stable_disagreements = []
        variable_cases = []
        for image in images:
            for key in {r["fault_signature"] for r in rows}:
                predictions = [{r["pred_class"] for r in rows if r["image_id"] == image
                                and r["fault_signature"] == key and r["injection_path"] == path}
                               for path in ("static_single", "dynamic")]
                if any(len(p) > 1 for p in predictions):
                    variable_cases.append({"image_id": image, "fault_signature": key})
                elif predictions[0] != predictions[1]:
                    stable_disagreements.append({"image_id": image, "fault_signature": key})
        if stable_disagreements:
            raise ProtocolError("Consistency gate failed: stable prediction disagreement between paths. Inspect delays/builds; this limited sample cannot distinguish timing bias from a mechanism bug.")
        if report["diagnosis"]["nominal_delay_mismatches"]:
            raise ProtocolError("Consistency gate failed: nominal timer delays differ between paths.")
        pair = diagnostic_pair(pool) if campaign.cfg.adaptive.combination_domain == "mixed" else None
        distributed = []
        if pair:
            for rep in range(campaign.cfg.adaptive.workflow.diagnostic_repetitions):
                for image in images:
                    row = {**client.run_image(pair, image), "repetition": rep, "faults": [asdict(f) for f in pair]}
                    distributed.append(row)
                    with (output / "distributed_observations.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    if (row.get("status") != "ok" or not full_application(row, 2)
                            or not truth(row.get("job_ack_seen", False)) or row.get("firmware_hash") != client.firmware_hash):
                        raise ProtocolError("Consistency gate failed: distributed pair lacks complete member application.")
        if not campaign.cfg.adaptive.workflow.temporal_search_enabled:
            temporal_diagnostic(campaign, output, golden)
        client.clear_group()
        # Fault-free rerun after clearing verifies that injection state did not leak.
        campaign._workflow_phase = "golden_search"
        again = client.run_golden()
        if {i: (r["label"], r["pred_class"]) for i, r in again.items()} != {
                i: (r["label"], r["pred_class"]) for i, r in golden.items()}:
            raise ProtocolError("Consistency gate failed: fault-free state changed after clear_group.")
        if any(again[i].get("output_int8") != golden[i].get("output_int8") for i in golden):
            raise ProtocolError("Consistency gate failed: fault-free output changed after clear_group.")
        atomic_write_json(output / "gate.json", {"passed": True, "context": campaign.context,
            "faults": [asdict(f) for f in faults], "development_image_ids": images,
            "trials": report["observations"], "distributed_trials": len(distributed),
            "within_path_variable_cases": variable_cases,
            "interpretation": "Limited consistency check; no timing equivalence or historical SFI reproduction claim."})
    except BaseException as exc:
        atomic_write_json(output / "gate.json", {"passed": False, "context": campaign.context,
            "error": f"{type(exc).__name__}: {exc}"})
        raise


def temporal_diagnostic(campaign, output, golden):
    """Small complementary SFI on development only; never feeds search or cache."""
    from dataclasses import replace
    from riftv.targeted_metrics import targeted_metrics
    from riftv.output_metrics import summarize_outputs
    import pandas as pd
    w = campaign.cfg.adaptive.workflow
    if w.temporal_slot_count == 1:
        return
    campaign._workflow_phase = "temporal_diagnostic"
    images = []
    for source in (True, False):
        images += [i for i in campaign.split["search"] if golden[i]["label"] == golden[i]["pred_class"]
                   and (golden[i]["label"] == campaign.cfg.adaptive.source_class) == source][:w.temporal_images_per_arm]
    faults = representative_faults(campaign._workflow_pool, w.temporal_faults)
    summaries = []
    # Each coordinate retains its slot COUNT. slot 0/1 and 0/3 are never aliases.
    for base in faults:
        for fault in [base, *(replace(base, slot=s, slots=w.temporal_slot_count) for s in range(w.temporal_slot_count))]:
            rows = []
            for image in images:
                row = {**campaign.client.run_image((fault,), image), "fault": asdict(fault),
                       "temporal_namespace": f"slots_{fault.slots}"}
                rows.append(row)
                with (output / "temporal_observations.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            summaries.append({**asdict(fault), "nominal_fraction": (fault.slot + .5)/fault.slots,
                **targeted_metrics(rows, campaign.cfg.adaptive.source_class, campaign.cfg.adaptive.target_class, 1),
                **summarize_outputs(rows), "observed_delay_us": sorted({r["delay_us"] for r in rows if "delay_us" in r})})
    pd.DataFrame(summaries).to_csv(output / "temporal_summary.csv", index=False)
    atomic_write_json(output / "temporal_plan.json", {"original_slot_count": 1, "complementary_slot_count": w.temporal_slot_count,
        "development_image_ids": images, "configurations": len(summaries), "faulted_inferences": len(summaries)*len(images),
        "used_for_selection": False, "historical_sfi_preserved": True,
        "limitations": "Exploratory sampled SFI, one observation per image/configuration. Slots are nominal centres of current measured operator means; clamping and interrupt jitter can collapse actual instants. No temporal optimum or internal-activation claim."})


def run_workflow(cfg, output, client=None, progress=None):
    """Search, freeze, independently validate, report; same command resumes each phase."""
    from riftv.adaptive_campaign import AdaptiveCampaign
    from riftv.scientific_report import generate_report
    configure_exclusions(cfg)
    validation_data(cfg)  # Never create or replace data after flashing.
    output = Path(output)
    audit = output / "audit"
    validation_exposure(cfg, audit)
    campaign = AdaptiveCampaign(cfg, audit, client, progress)
    campaign._retain_client = True
    clock_path = audit / "workflow_state.json"
    state = json.loads(clock_path.read_text(encoding="utf-8")) if clock_path.exists() else {
        "started_utc": datetime.now(timezone.utc).isoformat(), "active_elapsed_s": 0., "sessions": 0}
    state["sessions"] += 1
    start = time.monotonic()
    try:
        if not (audit / "selection_frozen.json").exists():
            campaign.search()
        # Existing engine locks optimization once validation starts; even an
        # interrupted golden validation pass cannot return to selection.
        campaign.evaluate()
        state["completed"] = True
        state.pop("last_error", None)
    except BaseException as exc:
        state.update(completed=False, last_error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        state["active_elapsed_s"] += time.monotonic() - start
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(clock_path, state)
        campaign.progress.close()
        if campaign.owns_client and campaign.client:
            campaign.client.stream.close()
    return generate_report(output)


def execute_steps(cfg, output, steps, args, progress=None):
    """CLI adapter: preserve original build/flash implementation and public CLI."""
    from riftv.experiment import Experiment
    from riftv.scientific_report import generate_report
    if steps - {"all", "prepare", "build", "flash", "run", "adaptive-run", "adaptive-report"}:
        raise ValueError("The consolidated YAML uses --step prepare/build/flash, adaptive-run or adaptive-report. Historical commands require their historical YAML.")
    configure_exclusions(cfg)
    exp = Experiment(cfg)
    exp.out_dir = Path(output) / "audit"
    if "adaptive-report" in steps:
        if len(steps) != 1:
            raise ValueError("Regenerate reports separately from hardware steps.")
        return generate_report(output)
    if "prepare" in steps or "all" in steps:
        prepare_workflow(cfg, exp.out_dir, args.mnist_pool)
        exp.prepare()
    if "build" in steps or "all" in steps:
        exp.build(verbose=args.verbose)
    if "flash" in steps or "all" in steps:
        exp.flash(upload_port=args.upload_port, verbose=args.verbose)
    if steps & {"all", "run", "adaptive-run"}:
        return run_workflow(cfg, output, progress=progress)
    return exp.out_dir / "experiment_plan.json"
