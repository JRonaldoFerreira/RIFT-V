"""All 90 ordered MNIST transitions from one audited physical SFI, host only."""
from __future__ import annotations

import copy
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from riftv.adaptive_search import selection_key, GroupDomain, RegisterFault
from riftv.adaptive_sfi import import_sfi, labels_from_subset, sha256, split_images, EXPERIMENT_PROTOCOL
from riftv.adaptive_storage import atomic_write_json
from riftv.targeted_metrics import targeted_metrics, truth


def difficulty(best_asr, supported, settings):
    if not supported or best_asr is None:
        return "indeterminate"
    if best_asr >= settings.easy_at:
        return "easy"
    if best_asr > settings.intermediate_high_above:
        return "intermediate_high"
    if best_asr >= settings.difficult_below:
        return "intermediate"
    return "difficult"


def profiles_from_observations(grouped, golden, labels, search_ids, settings, adaptive, audit_ready=True, progress=None):
    """Pure calculation; missing/inferred pairs remain failures in the fixed denominator."""
    eligible = Counter(int(labels[i]) for i in search_ids if golden.get(i) == labels[i])
    profiles, individuals = [], []
    scan_started = time.monotonic()
    # Index and fill fixed-denominator observations once; metrics only read rows.
    prepared = []
    if progress:
        progress({"event": "work_started", "category": "TRANSITION SCAN",
                  "phase": "Indexing audited transition observations", "total": len(grouped)})
    for index, (fault, observed) in enumerate(sorted(grouped.items()), 1):
        indexed = {int(r["image_id"]): r for r in observed}
        if len(indexed) != len(observed):
            raise ValueError("Duplicate physical fault/image observations")
        rows = [indexed.get(i, {"image_id": i, "label": int(labels[i]),
            "golden_pred_class_ref": golden.get(i, -1), "pred_class": -1,
            "status": "not_executed", "inferred": True, "dispatched": False}) for i in search_ids]
        prepared.append((fault, indexed, rows))
        if progress and (index == 1 or index % 16 == 0 or index == len(grouped)):
            progress({"event": "work_progress", "completed": index, "total": len(grouped)})
    for source in range(10):
        for target in range(10):
            if source == target:
                continue
            stage = f"Current transition: {source} -> {target}"
            if progress:
                progress({"event": "work_started", "category": "TRANSITION SCAN",
                          "phase": stage, "completed": len(profiles), "total": 90, "started_at": scan_started})
            candidates = []
            for index, (fault, indexed, rows) in enumerate(prepared, 1):
                if progress and (index == 1 or index % 16 == 0 or index == len(prepared)):
                    progress({"event": "work_progress", "category": "TRANSITION SCAN",
                              "completed": len(profiles), "total": 90,
                              "detail": f"groups={index - 1}/{len(prepared)} observations/group={len(rows)}"})
                metrics = targeted_metrics(rows, source, target, 1)
                source_rows = [r for r in rows if r.get("label") == source and golden.get(r["image_id"]) == source]
                source_available = sum(not truth(r.get("inferred", False)) and r.get("status") == "ok" and r.get("pred_class", -1) >= 0 for r in source_rows)
                source_availability = source_available / eligible[source] if eligible[source] else 0.
                source_full_completion = metrics["source_complete"] / eligible[source] if eligible[source] else 0.
                complete = len(indexed) == len(search_ids) and all(
                    not truth(r.get("inferred", False)) and r.get("status") != "not_executed" for r in rows)
                viable = (complete and eligible[source] >= settings.min_source_images
                          and metrics["control_attempts"] > 0
                          and metrics["availability"] >= settings.min_availability
                          and metrics["application_coverage"] >= settings.min_application_coverage
                          and source_availability >= settings.min_availability
                          and source_full_completion >= settings.min_application_coverage
                          and metrics["source_complete"] > 0)
                row = {"source": source, "target": target, "fault": asdict(fault), **metrics,
                       "source_availability": source_availability,
                       "source_full_completion": source_full_completion,
                       "physically_complete": complete, "viable": viable, "group_size": 1}
                candidates.append(row)
                individuals.append(row)
            valid = [r for r in candidates if r["viable"]]
            valid.sort(key=lambda r: selection_key(r, adaptive), reverse=True)
            best = valid[0] if valid else None
            buckets = Counter((r["fault"]["op"], r["fault"]["slot"], r["fault"]["slots"]) for r in valid)
            combinable = sum(n for n in buckets.values() if n >= 2)
            domain = GroupDomain([RegisterFault(**r["fault"]) for r in valid],
                                 min(2, adaptive.max_group_size), adaptive.combination_domain)
            compatible_pairs = domain.counts.get(2, 0)
            if adaptive.combination_domain == "inter_operator":
                combinable = len(valid) if compatible_pairs else 0
            elif not compatible_pairs:
                combinable = 0
            supported = audit_ready and bool(best) and eligible[source] >= settings.min_source_images
            category = difficulty(best["asr_integral"] if best else None, supported, settings)
            recommend = category in ("intermediate", "intermediate_high", "difficult") and combinable >= 2
            reason = ("Supported transition with compatible seeds; prioritize intermediate ASR" if recommend
                      else "Insufficient audited support or incomplete evidence" if category == "indeterminate"
                      else "No compatible pair in the chosen combination domain" if combinable < 2
                      else "Single-fault ASR already high; limited headroom")
            values = [r["asr_integral"] for r in candidates]
            profiles.append({"source": source, "target": target, "difficulty": category,
                "best_fault": best["fault"] if best else None,
                "best_asr": best["asr_integral"] if best else None,
                "successes": best["target_successes"] if best else 0, "denominator": eligible[source],
                "asr_wilson_descriptive": best["asr_wilson_descriptive"] if best else None,
                "availability": best["availability"] if best else None,
                "full_application_coverage": best["application_coverage"] if best else None,
                "source_availability": best["source_availability"] if best else None,
                "source_full_completion": best["source_full_completion"] if best else None,
                "preservation": best["preservation_integral"] if best else None,
                "preserved": best["preserved"] if best else None,
                "control_denominator": best["control_attempts"] if best else None,
                "golden_correct_source": eligible[source], "viable_candidates": len(valid),
                "combinable_candidates": combinable,
                "compatible_pairs": compatible_pairs,
                "combination_domain": adaptive.combination_domain,
                "candidates_by_operator_slot": {f"{op}:{slot}:{slots}": n for (op, slot, slots), n in sorted(buckets.items())},
                "individual_count": len(candidates), "nonzero_count": sum(v > 0 for v in values),
                "intermediate_count": sum(settings.difficult_below <= v <= settings.intermediate_high_above for v in values),
                "high_count": sum(v >= settings.easy_at for v in values),
                "asr_mean": float(np.mean(values)) if values else None,
                "asr_quantiles": np.quantile(values, [0, .25, .5, .75, 1]).tolist() if values else None,
                "recommended": recommend, "reason": reason,
                "support_warning": None if eligible[source] >= settings.min_source_images else
                    "Expand ALL class quotas in a new dataset/config; rerun SFI. Do not lower support silently."})
            if progress:
                progress({"event": "work_progress", "category": "TRANSITION SCAN",
                          "completed": len(profiles), "total": 90, "detail": stage})
                progress({"event": "transition_completed", "source": source, "target": target,
                          "completed": len(profiles), "total": 90})
    if progress:
        progress({"event": "work_completed", "category": "TRANSITION SCAN", "phase": "Transition scan complete",
                  "completed": len(profiles), "total": 90})
    priority = {"intermediate": 0, "intermediate_high": 1, "difficult": 2}
    recommendations = sorted([p for p in profiles if p["recommended"]],
        key=lambda p: (priority[p["difficulty"]], -p["compatible_pairs"], -p["golden_correct_source"], p["source"], p["target"]))
    return profiles, individuals, recommendations, dict(eligible)


def scan_transitions(cfg, output_dir, progress=None, *, split=None, audited=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if progress:
        progress({"event": "phase_started", "phase": "Preparing transition scan from existing SFI"})
    split = split if split is not None else split_images(cfg)
    # Only in-memory observations from this invocation may be reused. Every new
    # invocation/resume still audits all source hashes; no disk audit cache.
    captured = audited if audited is not None else {}
    if audited is None:
        import_sfi(cfg, out / "sfi_audit", split, strict=False, capture=captured, progress=progress)
    audit = captured["audit"]
    labels = labels_from_subset(cfg.subset_npz_path)
    profiles, individuals, recommendations, eligible = profiles_from_observations(
        captured["grouped"], captured["golden"], labels, split["search"],
        cfg.transition_discovery, cfg.adaptive, audit["search_ready"], progress=progress)
    if progress:
        progress({"event": "phase_started", "phase": "Writing transition scan reports and hashes"})
    atomic_write_json(out / "transition_profiles.json", profiles)
    pd.DataFrame(profiles).to_csv(out / "transition_profiles.csv", index=False)
    pd.DataFrame(recommendations, columns=list(profiles[0])).to_csv(out / "transition_recommendations.csv", index=False)
    matrix = pd.DataFrame(np.nan, index=range(10), columns=range(10))
    for p in profiles:
        matrix.loc[p["source"], p["target"]] = p["best_asr"]
    matrix.to_csv(out / "transition_matrix.csv", index_label="source_to_target")
    pd.DataFrame(individuals).to_csv(out / "transition_individuals.csv", index=False)
    atomic_write_json(out / "transition_discovery_manifest.json", {
        "schema_version": 2, "experiment_protocol": EXPERIMENT_PROTOCOL, "source_csv_sha256": captured["csv_sha256"],
        "source_manifest_sha256": captured["manifest_sha256"], "subset_sha256": split["subset_sha256"],
        "model_sha256": sha256(cfg.tflite_path), "split": split, "settings": asdict(cfg.transition_discovery),
        "audit_ready": audit["search_ready"], "audit_blockers": audit["blockers"],
        "golden_correct_search_by_class": {str(i): eligible.get(i, 0) for i in range(10)},
        "discovery_policy": "All discovery images; golden-correct denominators; development/selection only",
        "transition_count": len(profiles), "validation_used": False,
        "selection_bias": "Maximum across many faults is selection biased; Wilson intervals and distributions are descriptive, not unbiased estimates or causal synergy",
        "artifacts": {name: sha256(out / name) for name in ("transition_profiles.json", "transition_profiles.csv",
            "transition_recommendations.csv", "transition_matrix.csv", "transition_individuals.csv")}})
    return profiles, recommendations


def format_profiles(profiles):
    lines = ["X -> Y | difficulty | best ASR (successes/eligible) | viable/combinable | recommendation"]
    for p in profiles:
        value = f"{p['best_asr']:.1%}" if p["best_asr"] is not None else "unknown"
        lines.append(f"{p['source']} -> {p['target']} | {p['difficulty']} | {value} ({p['successes']}/{p['denominator']}) | "
                     f"{p['viable_candidates']}/{p['combinable_candidates']} | {p['reason']}")
    return "\n".join(lines)


def generate_transition_configs(cfg, discovery_dir, destination, transitions=None, mode=None):
    """Recommendation mode waits by returning without files; generation never runs hardware."""
    out, destination = Path(discovery_dir), Path(destination)
    manifest = json.loads((out / "transition_discovery_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("experiment_protocol") != EXPERIMENT_PROTOCOL
            or manifest["split"] != split_images(cfg)
            or manifest["subset_sha256"] != sha256(cfg.subset_npz_path)
            or manifest["model_sha256"] != sha256(cfg.tflite_path)
            or manifest["source_csv_sha256"] != sha256(cfg.resolve_path(cfg.adaptive.initial_sfi_csv))
            or manifest["settings"] != asdict(cfg.transition_discovery)):
        raise ValueError("Discovery identity/config changed; rerun transition scan")
    source_manifest = (cfg.resolve_path(cfg.adaptive.initial_sfi_manifest) if cfg.adaptive.initial_sfi_manifest
                       else cfg.resolve_path(cfg.adaptive.initial_sfi_csv).parent / "run_manifest.json")
    if manifest["source_manifest_sha256"] != sha256(source_manifest):
        raise ValueError("SFI manifest changed; rerun transition scan")
    for name, digest in manifest["artifacts"].items():
        if sha256(out / name) != digest:
            raise ValueError("Discovery artifact changed")
    if not manifest["audit_ready"]:
        raise ValueError("SFI audit incomplete; cannot generate runnable experiments from incompatible evidence")
    profiles = json.loads((out / "transition_profiles.json").read_text(encoding="utf-8"))
    mode = mode or cfg.transition_discovery.mode
    if mode not in ("manual", "recommendation", "automatic"):
        raise ValueError("Unknown selection mode")
    if transitions:
        chosen = list(dict.fromkeys(tuple(pair) for pair in transitions))
    elif mode == "manual":
        chosen = [(cfg.adaptive.source_class, cfg.adaptive.target_class)]
    elif mode == "automatic":
        rank = pd.read_csv(out / "transition_recommendations.csv")
        chosen = list(zip(rank.source.astype(int), rank.target.astype(int)))[:cfg.transition_discovery.auto_count]
    else:
        return []
    lookup = {(p["source"], p["target"]): p for p in profiles}
    if any(pair not in lookup for pair in chosen):
        raise ValueError("MNIST transitions require different source/target in 0..9")
    raw = yaml.safe_load(cfg._config_path.read_text(encoding="utf-8"))
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for source, target in chosen:
        generated = copy.deepcopy(raw)
        name = f"adaptive_{source}_to_{target}"
        generated["experiment"] = {"name": name, "description": "Balanced SFI directed combinatorial investigation"}
        generated["model"] = {"tflite": str(cfg.tflite_path), "subset_npz": str(cfg.subset_npz_path)}
        generated["firmware"]["src_dir"] = str(cfg.firmware_src_path)
        if cfg.firmware.sdkconfig_defaults:
            generated["firmware"]["sdkconfig_defaults"] = str(cfg.resolve_path(cfg.firmware.sdkconfig_defaults))
        for key in ("input_npz", "planning_baseline_run"):
            if generated.get("balanced_dataset", {}).get(key):
                generated["balanced_dataset"][key] = str(cfg.resolve_path(generated["balanced_dataset"][key]))
        a = generated["adaptive"]
        a.update(source_class=source, target_class=target,
                 initial_sfi_csv=str(cfg.resolve_path(cfg.adaptive.initial_sfi_csv)),
                 initial_sfi_manifest=str(source_manifest.resolve()),
                 search_image_ids=manifest["split"]["search"])
        a["validation"]["subset_npz"] = str(cfg.subset_npz_path.parent / f"{cfg.subset_npz_path.stem}_validation_source_{source}.npz")
        generated["transition_discovery"]["mode"] = "manual"
        generated["output"]["dir"] = str(cfg._root.parent / "runs" / (name + "_search_validation_v2"))
        path = destination / f"{name}.yaml"
        text = yaml.safe_dump(generated, sort_keys=False, allow_unicode=True)
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Preserve previous experiment config: {path}")
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    atomic_write_json(out / "transition_selection.json", {"mode": mode, "chosen": [lookup[p] for p in chosen],
        "validation_used": False, "hardware_started": False,
        "discovery_manifest_sha256": sha256(out / "transition_discovery_manifest.json"),
        "configs": {str(p.resolve()): sha256(p) for p in paths}})
    return paths


def compare_experiments(run_dirs, output_dir):
    rows, protocols = [], set()
    for directory in map(Path, run_dirs):
        frozen = json.loads((directory / "best_group.json").read_text(encoding="utf-8"))
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        config = manifest.get("config", {})
        protocol = manifest.get("experiment_protocol", "legacy-search-holdout")
        protocols.add(protocol)
        if len(protocols) > 1:
            raise ValueError("Compare historical and search-validation-v2 experiments separately; incompatible protocols.")
        phases = {"search": {"methods": frozen["selected"]}}
        for phase, name in (("holdout", "holdout_report.json"), ("validation", "validation_report.json")):
            if (directory / name).exists():
                phases[phase] = json.loads((directory / name).read_text(encoding="utf-8"))
        for phase, report in phases.items():
            for method, score in report["methods"].items():
                rows.append({"run": str(directory.resolve()), "context": frozen["context"], "phase": phase,
                             "experiment_protocol": protocol, "source": config.get("source_class"), "target": config.get("target_class"),
                             "group_size": score.get("group_size", len(score.get("faults", []))),
                             "method": method, **{k: score.get(k) for k in ("asr_integral",
                                "target_successes", "source_attempts", "preservation_integral", "preserved",
                                "control_attempts", "availability", "application_coverage",
                                "completed", "dispatched", "full_application", "evaluation_completed", "early_stopped")}})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "experiments_comparison.csv", index=False)
    atomic_write_json(output_dir / "experiments_comparison.json", {"rows": rows, "validation_used_for_reselection": False})
    return rows
