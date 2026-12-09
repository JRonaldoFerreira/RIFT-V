"""Auditable import of conventional single-fault RegisterFI observations."""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from riftv.adaptive_search import RegisterFault, selection_key
from riftv.config import DISCOVERY_REGISTER_EXCLUSIONS, ExperimentConfig
from riftv.population import ModelIntrospector, RISCV_REGISTERS
from riftv.targeted_metrics import full_application, targeted_metrics, truth

EXPERIMENT_PROTOCOL = "search-validation-v2"


def sha256(path: Path, progress=None) -> str:
    digest = hashlib.sha256()
    done = 0
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
            done += len(block)
            if progress is not None:
                progress(done)
    return digest.hexdigest()


def labels_from_subset(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        for key in ("labels", "y_test", "y"):
            if key in data:
                labels = np.asarray(data[key])
                if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
                    raise ValueError("Adaptive mode requires a one-dimensional label array.")
                return labels.astype(int)
    raise ValueError("Subset has no labels/y_test/y array.")


def split_images(cfg: ExperimentConfig) -> dict:
    """Freeze discovery IDs without an internal evaluation partition.

    search_image_ids optionally limits development data in non-balanced runs.
    It never defines an independent evaluation set.
    """
    from riftv.adaptive_validation import load_arrays, image_hash
    a = cfg.adaptive
    images, labels, original_ids = load_arrays(cfg.subset_npz_path)
    if cfg.balanced_dataset.enabled:
        from riftv.balanced_dataset import verify_balanced
        verify_balanced(cfg)
        if a.search_image_ids and sorted(a.search_image_ids) != list(range(len(labels))):
            raise ValueError("Balanced discovery requires ALL images; remove search_image_ids.")
    search = sorted(a.search_image_ids or list(range(len(labels))))
    if (not search or any(type(i) is not int or i < 0 or i >= len(labels) for i in search)
            or len(set(search)) != len(search)):
        raise ValueError("Adaptive image IDs must be unique and inside the compiled NPZ subset.")
    if not np.any(labels[search] == a.source_class) or not np.any(labels[search] != a.source_class):
        raise ValueError("Discovery needs source images and other-class controls.")
    manifest_path = cfg.subset_npz_path.with_suffix(".manifest.json")
    return {"protocol": EXPERIMENT_PROTOCOL, "search": search,
            "subset_sha256": sha256(cfg.subset_npz_path), "seed": a.seed,
            "original_ids": original_ids.tolist(), "labels": labels.tolist(),
            "image_sha256": [image_hash(x) for x in images],
            "distribution": dict(sorted(Counter(map(str, labels)).items())),
            "search_distribution": dict(sorted(Counter(map(str, labels[search])).items())),
            "development_subset": len(search) != len(labels),
            "dataset_manifest_sha256": sha256(manifest_path) if manifest_path.exists() else None}


def _select_seed_rows(ranking, a, balanced=False):
    """Apply shared requested quotas, preserving each policy's selection method."""
    exploit_n, explore_n = a.seed_quotas()
    exploit = ranking[:exploit_n]
    selected = list(exploit)
    if a.pool_policy == "stratified":
        from riftv.adaptive_search import diverse_seed_rows
        # Only the exploration quota uses the existing stratification algorithm.
        selected.extend(diverse_seed_rows(ranking[len(exploit):],
                                         a.candidate_pool_size - len(exploit), a.seed))
    elif a.pool_policy == "legacy":
        represented = {(r["fault"]["op"], r["fault"]["reg"]) for r in selected}
        for row in ranking[len(exploit):]:
            stratum = (row["fault"]["op"], row["fault"]["reg"])
            if len(selected) >= a.candidate_pool_size:
                break
            if stratum not in represented:
                selected.append(row)
                represented.add(stratum)
        if balanced and a.candidate_pool_size >= 2:
            # Reserve exploration for compatible pairs, including weak individual
            # seeds. A collection of isolated operator/slot seeds cannot form groups.
            from collections import defaultdict
            buckets = defaultdict(list)
            for row in ranking:
                f = row["fault"]
                buckets[(f["op"], f["slot"], f["slots"])].append(row)
            selected = list(exploit)
            for bucket in sorted(buckets):
                rows = buckets[bucket]
                if len(rows) < 2:
                    continue
                present = [r for r in selected if (r["fault"]["op"], r["fault"]["slot"], r["fault"]["slots"]) == bucket]
                needed = 2 - min(2, len(present))
                additions = [r for r in reversed(rows) if r not in selected][:needed]
                if len(selected) + len(additions) <= a.candidate_pool_size:
                    selected.extend(additions)
            for row in ranking:
                if len(selected) == a.candidate_pool_size:
                    break
                if row not in selected:
                    selected.append(row)
            pairs = Counter((r["fault"]["op"], r["fault"]["slot"], r["fault"]["slots"]) for r in selected)
            compatible = next((rows for rows in buckets.values() if len(rows) >= 2), None)
            if compatible and max(pairs.values(), default=0) < 2:
                pair = [compatible[0], compatible[-1]]
                prefix = [r for r in selected if r not in pair]
                selected = prefix[:max(0, a.candidate_pool_size - 2)] + pair
        for row in ranking[len(exploit):]:
            if len(selected) >= a.candidate_pool_size:
                break
            if row not in selected:
                selected.append(row)
    else:
        raise ValueError("adaptive.pool_policy must be legacy or stratified.")

    exploit_faults = {RegisterFault(**r["fault"]) for r in exploit}
    selected_seeds = [{"fault": r["fault"],
                       "category": "exploitation" if RegisterFault(**r["fault"]) in exploit_faults
                       else "exploration"} for r in selected]
    actual_exploit = sum(r["category"] == "exploitation" for r in selected_seeds)
    actual_explore = len(selected) - actual_exploit
    deviations = []
    if explore_n / a.candidate_pool_size != a.exploration_fraction:
        deviations.append({"reason": "integer_quota_rounding",
                           "detail": "Exploration is rounded up; exploitation is the complementary integer quota."})
    if len(ranking) < a.candidate_pool_size:
        deviations.append({"reason": "insufficient_eligible_candidates",
                           "detail": "Keep available candidates without replacement; exploitation prefix has priority.",
                           "available": len(ranking), "requested": a.candidate_pool_size})
    if actual_exploit < len(exploit):
        deviations.append({"reason": "legacy_balanced_compatible_pair_reservation",
                           "detail": "Existing compatible-pair fallback replaced exploitation seeds; categories reflect retained coordinates.",
                           "replaced_exploitation_seeds": len(exploit) - actual_exploit})
    return selected, {"requested_pool_size": a.candidate_pool_size,
                      "effective_pool_size": len(selected),
                      "exploration_fraction": a.exploration_fraction,
                      "effective_exploration_fraction": actual_explore / len(selected) if selected else None,
                      "requested_exploitation_seeds": exploit_n,
                      "requested_exploration_seeds": explore_n,
                      "exploitation_seeds": actual_exploit,
                      "exploration_seeds": actual_explore,
                      "pool_policy": a.pool_policy, "seed": a.seed,
                      "rounding_rule": "ceil(candidate_pool_size * exploration_fraction)",
                      "quotas_met": (actual_exploit, actual_explore) == (exploit_n, explore_n),
                      "deviations": deviations, "selected_seeds": selected_seeds}


def import_sfi(cfg: ExperimentConfig, output_dir: Path, split: dict, strict=True, capture=None, progress=None) -> list[RegisterFault]:
    started = time.monotonic()

    def emit(kind, stage, completed=0, total=None, detail=""):
        if progress is not None:
            progress({"event": kind, "category": "SFI", "phase": stage,
                      "completed": completed, "total": total, "detail": detail,
                      "elapsed_s": time.monotonic() - started})

    def checked_hash(artifact):
        size = artifact.stat().st_size
        stage = "Verifying SHA256: " + str(artifact)
        emit("work_started", stage, total=size, detail=f"bytes={size}")
        digest = sha256(artifact, lambda done: emit("work_progress", stage, done, size))
        emit("work_completed", stage, size, size, "hash computed; comparing manifest")
        return digest

    emit("work_started", "Checking existing SFI artifacts")
    a = cfg.adaptive
    if not a.initial_sfi_csv:
        raise ValueError("Set adaptive.initial_sfi_csv to an audited conventional RegisterFI run first.")
    path = cfg.resolve_path(a.initial_sfi_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Initial SFI CSV absent: {path}. Run the conventional YAML campaign first.")
    manifest_path = (cfg.resolve_path(a.initial_sfi_manifest) if a.initial_sfi_manifest
                     else path.parent / "run_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if manifest.get("adaptive_enabled") or manifest.get("multi_injection_enabled"):
        raise ValueError("Initial SFI must come from a conventional single-fault campaign.")
    blockers = []
    expected = {"model_sha256": checked_hash(cfg.tflite_path), "subset_sha256": checked_hash(cfg.subset_npz_path),
                "fault_duration": cfg.campaign.fault_duration, "campaign_type": "register"}
    for key, value in expected.items():
        if key not in manifest:
            blockers.append(f"Missing source manifest field: {key}")
        elif manifest[key] != value:
            raise ValueError(f"SFI provenance mismatch: {key}. Do not mix builds, model, data or fault duration.")
    for key in ("firmware_sha256", "config_sha256"):
        value = manifest.get(key, "")
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            blockers.append(f"Missing/invalid source {key}")
    for key, names in (("firmware_sha256", ["firmware.bin"]), ("config_sha256", ["config.yaml", "config.json"])):
        artifact = next((path.parent / name for name in names if (path.parent / name).is_file()), None)
        if artifact is None:
            blockers.append(f"Source artifact absent: {' or '.join(names)}")
        elif manifest.get(key) and checked_hash(artifact) != manifest[key]:
            raise ValueError(f"Source artifact hash mismatch: {artifact.name}")
    if "seed" not in manifest.get("sampling", {}):
        blockers.append("Missing source sampling.seed")
    source_register = (manifest.get("resolved_config") or {}).get("campaign", {}).get("register")
    if source_register is None:
        blockers.append("Missing source resolved register population")
    else:
        expected_register = cfg.campaign.register
        for key in ("registers", "bits", "slot_count", "target_ops"):
            if source_register.get(key) != getattr(expected_register, key):
                blockers.append(f"Source register population mismatch: {key}")
    for artifact_name, hash_field in (("results.csv", "results_sha256"),
                                      ("selected_register_faults.csv", "selected_faults_sha256")):
        artifact = path.parent / artifact_name
        if not artifact.is_file():
            blockers.append(f"Source artifact absent: {artifact_name}")
        elif not manifest.get(hash_field):
            blockers.append(f"Missing source {hash_field}")
        elif checked_hash(artifact) != manifest[hash_field]:
            raise ValueError(f"Source artifact hash mismatch: {artifact_name}")
    csv_hash = checked_hash(path)
    hash_key = "classified_results_sha256" if path.name == "classified_results.csv" else "results_sha256"
    if manifest.get(hash_key) is None:
        blockers.append(f"Missing source {hash_key}")
    elif manifest[hash_key] != csv_hash:
        raise ValueError("SFI CSV hash disagrees with its manifest.")
    emit("work_started", "Reading existing SFI CSV", detail=f"path={path} bytes={path.stat().st_size}")
    df = pd.read_csv(path, low_memory=False)
    emit("work_completed", "Reading existing SFI CSV", len(df), len(df), f"observations loaded={len(df)}")
    emit("work_started", "Checking golden references and grouping SFI records", total=len(df))
    required = {"image_id", "fault_id", "pred_class", "status", "injection_status", "fault_model"}
    if not required <= set(df):
        raise ValueError(f"SFI CSV is missing columns: {sorted(required - set(df))}")
    golden = {}
    golden_conflicts = set()
    # Independent golden phase is preferred. Classified CSVs also carry the
    # reference joined by classify_results; contradictory references are rejected.
    if "phase" in df:
        for row in df[df.phase == "golden"].to_dict("records"):
            if row.get("status") == "ok":
                image, pred = int(row["image_id"]), int(row["pred_class"])
                if image in golden and golden[image] != pred:
                    golden_conflicts.add(image)
                golden[image] = pred
    faults = df[(df.fault_model == "register") & (df.fault_id >= 0)].copy()
    if faults.duplicated(["fault_id", "image_id"]).any():
        raise ValueError("Duplicate fault/image observations; audit attempts before importing SFI")
    if "mode" in faults and (faults["mode"].dropna() != "fault").any():
        raise ValueError("Initial SFI must contain individual faults, not precomputed groups.")
    # Resolve golden references before processing crashes with missing echoes,
    # independently of CSV order. Never silently select one conflicting value.
    records = faults.to_dict("records")
    emit("work_started", "Resolving SFI golden references", total=len(records))
    for processed, row in enumerate(records, 1):
        if processed == 1 or processed % 256 == 0 or processed == len(records):
            emit("work_progress", "Resolving SFI golden references", processed - 1, len(records))
        if pd.isna(row["image_id"]):
            continue
        image = int(row["image_id"])
        for name in ("golden_pred_class_ref", "golden_pred_class"):
            value = row.get(name)
            if value is not None and pd.notna(value) and value >= 0:
                if image in golden and golden[image] != int(value):
                    golden_conflicts.add(image)
                golden[image] = int(value)
    if golden_conflicts:
        blockers.append(f"Contradictory golden for image IDs: {sorted(golden_conflicts)}")
    # Recover coordinates from selected_register_faults.csv when necessary.
    selected_path = path.parent / "selected_register_faults.csv"
    selected = {}
    if selected_path.exists():
        selected = {int(r["fault_id"]): r for r in pd.read_csv(selected_path).to_dict("records")}
    labels = labels_from_subset(cfg.subset_npz_path)
    missing_pairs = None
    if manifest.get("selected_faults_count") != len(selected):
        blockers.append("Source selected_faults_count disagrees with selected list")
    if not selected:
        blockers.append("Source selected fault list is empty")
    else:
        observed_pairs = set(zip(faults["fault_id"].dropna().astype(int),
                                 faults["image_id"].fillna(-1).astype(int)))
        missing_pairs = len({(fid, image) for fid in selected for image in range(len(labels))}
                            - observed_pairs)
        if missing_pairs:
            blockers.append(f"Incomplete conventional SFI: {missing_pairs} selected fault/image pairs absent")
    emit("work_started", "Checking SFI coverage and model operator domain", detail=f"records={len(records)}")
    op_domain = {op.op_index for op in ModelIntrospector(cfg.tflite_path).collect_operators()
                 if op.op_name in cfg.campaign.register.target_ops}
    allowed_regs = {r[0] for r in RISCV_REGISTERS if cfg.campaign.register.registers == "all"
                    or r[1] in cfg.campaign.register.registers}
    allowed_bits = cfg.campaign.register.bits
    grouped, source_ids, exclusions = {}, {}, {}
    counts = {"rows_total": len(df), "fault_rows": len(faults), "ranking_rows": 0,
              "unused_discovery_rows": 0, "invalid_rows": 0, "inferred_rows": 0,
              "golden_ineligible_rows": 0}
    counts["missing_expected_fault_image_pairs"] = missing_pairs if selected else None
    counts["source_dispatched_rows"] = sum(not truth(r.get("inferred", False)) for r in records)
    emit("work_started", "Processing SFI observations", total=len(records))
    for processed, (index, row) in enumerate(zip(faults.index, records), 1):
        if processed == 1 or processed % 256 == 0 or processed == len(records):
            emit("work_progress", "Processing SFI observations", processed - 1, len(records), f"groups={len(grouped)}")
        try:
            image = int(row["image_id"])
            if not 0 <= image < len(labels):
                raise ValueError("image outside subset")
            if image not in split["search"]:
                counts["unused_discovery_rows"] += 1
                continue
            if image in golden_conflicts:
                raise ValueError("contradictory golden")
            label = row.get("label")
            if pd.notna(label) and int(label) != int(labels[image]):
                raise ValueError("CSV label disagrees with the hashed NPZ")
            refs = [int(v) for v in (row.get("golden_pred_class_ref"), row.get("golden_pred_class"))
                    if v is not None and pd.notna(v)]
            if image in golden:
                refs.append(golden[image])
            if not refs:
                raise ValueError("golden absent")
            if len(set(refs)) != 1:
                raise ValueError("contradictory golden")
            golden[image] = refs[0]
            fid = int(row["fault_id"])
            if cfg.balanced_dataset.enabled and fid not in selected:
                raise ValueError("fault ID outside frozen selected population")
            sel = selected.get(fid, {})
            def coord(name, fallback=None):
                value = row.get(name)
                if value is None or pd.isna(value):
                    value = sel.get(fallback or name)
                value_f = float(value)
                if not value_f.is_integer():
                    raise ValueError("non-integer coordinate")
                return int(value_f)
            fault = RegisterFault(coord("operator_index", "op_index"), coord("time_slot_index"),
                                  coord("time_slot_count"), coord("register_id"), coord("bit_index"))
            for column, value in (("op_index", fault.op), ("time_slot_index", fault.slot),
                                  ("time_slot_count", fault.slots), ("register_id", fault.reg), ("bit_index", fault.bit)):
                if column in sel and pd.notna(sel[column]) and float(sel[column]) != value:
                    raise ValueError("CSV coordinates disagree with selected_register_faults.csv")
            if fault.op not in op_domain or fault.reg not in allowed_regs or (
                allowed_bits != "all" and fault.bit not in allowed_bits
            ) or fault.slots != cfg.campaign.register.slot_count:
                raise ValueError("outside configured adaptive domain")
            inferred = truth(row.get("inferred", False))
            if cfg.balanced_dataset.enabled and row.get("status") == "ok":
                for field in ("result_seen", "job_ack_seen"):
                    if field in row and not truth(row[field]):
                        raise ValueError(f"Successful row has no physical {field}")
            counts["golden_ineligible_rows"] += int(labels[image]) != refs[0]
            counts["inferred_rows"] += inferred
            clean = {**row, "label": int(labels[image]), "golden_pred_class_ref": refs[0],
                     "dispatched": not inferred and truth(row.get("dispatched", True))}
            grouped.setdefault(fault, []).append(clean)
            source_ids.setdefault(fault, []).append({"csv_line": int(index) + 2, "fault_id": fid,
                                                     "image_id": image})
            counts["ranking_rows"] += 1
        except (ValueError, TypeError, OverflowError) as exc:
            reason = str(exc)
            counts["invalid_rows"] += 1
            exclusions[reason] = exclusions.get(reason, 0) + 1
    emit("work_completed", "Processing SFI observations", len(records), len(records), f"groups={len(grouped)}")
    ranking = []
    if not any(int(labels[i]) == a.source_class and golden.get(i) == a.source_class for i in split["search"]):
        blockers.append("No golden-correct source images in discovery")
    if cfg.balanced_dataset.enabled:
        missing_golden = sorted(set(split["search"]) - set(golden))
        if missing_golden:
            blockers.append(f"Missing search golden IDs: {missing_golden}")
        if counts["invalid_rows"]:
            blockers.append(f"Invalid search rows: {counts['invalid_rows']}")
    if capture is not None:
        capture.update(grouped=grouped, golden=golden, selected=selected, blockers=blockers,
                       csv_sha256=csv_hash, manifest_sha256=sha256(manifest_path) if manifest_path.exists() else None)
    candidate_exclusions = Counter()
    emit("work_started", "Ranking audited SFI groups", total=len(grouped))
    for processed, (fault, rows) in enumerate(grouped.items(), 1):
        if processed == 1 or processed % 16 == 0 or processed == len(grouped):
            emit("work_progress", "Ranking audited SFI groups", processed - 1, len(grouped))
        metrics = targeted_metrics(rows, a.source_class, a.target_class, 1)
        # Controls can prove that a fault was applied even when its individual
        # directed ASR is zero. Retain such seeds for combinatorial exploration.
        proven = any(r["label"] == r["golden_pred_class_ref"]
                     and r["status"] == "ok" and r["dispatched"] and full_application(r, 1) for r in rows)
        if metrics["completed"] == 0:
            candidate_exclusions["no_available_inferences"] += 1
            continue
        if not proven:
            candidate_exclusions["no_measured_full_application"] += 1
            continue
        ranking.append({**metrics, "group_size": 1, "fault": asdict(fault),
                        "source_rows": source_ids[fault]})
    # Historical SFI may have no output vectors. It proposes spatial seeds;
    # neural guidance uses only paired measurements on the current firmware.
    sfi_policy = replace(a, selection_policy="asr_then_preservation")
    ranking.sort(key=lambda r: (tuple(-v for v in selection_key(r, sfi_policy)),
                                -r["completed"], -r["source_attempts"], -r["control_attempts"],
                                json.dumps(r["fault"], sort_keys=True)))
    selected, selection_audit = _select_seed_rows(ranking, a, cfg.balanced_dataset.enabled)
    if not ranking:
        blockers.append("No eligible source-class individual with proven injection and audited golden")
    def coverage(rows):
        return {"operators": dict(sorted(Counter(str(r["fault"]["op"]) for r in rows).items())),
                "operator_register_contexts": len({(r["fault"]["op"], r["fault"]["reg"]) for r in rows}),
                "registers": dict(sorted(Counter(str(r["fault"]["reg"]) for r in rows).items())),
                "bit_quartiles": dict(sorted(Counter(str(r["fault"]["bit"] // 8) for r in rows).items())),
                "behaviours": dict(sorted(Counter(("directed" if r["asr_integral"] > 0 else "zero_asr") + "/" +
                    ("preserved" if r["preservation_integral"] >= .8 else "disruptive") for r in rows).items()))}
    report = {"source_csv": str(path), "source_csv_sha256": csv_hash,
              "source_manifest": manifest, "source_manifest_sha256": sha256(manifest_path) if manifest_path.exists() else None,
              "golden_policy": "golden prediction equals NPZ label; search IDs only; full measured injection",
              "counts": {**counts, "candidate_groups": len(grouped),
                         "candidate_retained": len(ranking),
                         "candidate_selected": len(selected)},
              "exclusions": exclusions, "candidate_exclusions": dict(candidate_exclusions),
              "register_population": {
                  "included": cfg.campaign.register.registers,
                  "excluded": DISCOVERY_REGISTER_EXCLUSIONS,
                  "experiment_scope": "directed discovery; general reliability campaigns may use all registers"},
              "selection": {**selection_audit, "policy": a.selection_policy,
                            "historical_ranking_policy": sfi_policy.selection_policy,
                            "min_source_attempts": a.min_source_attempts,
                            "min_control_attempts": a.min_control_attempts,
                            "coverage_available": coverage(ranking), "coverage_selected": coverage(selected),
                            "selected_faults": [r["fault"] for r in selected]},
              "search_ready": not blockers,
              "blockers": blockers, "ranking_is_exploratory": True,
              "retained_seeds": len(selected)}
    emit("work_started", "Writing SFI audit reports", detail=f"records={len(records)} groups={len(grouped)}")
    if capture is not None:
        capture["audit"] = report
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sfi_source_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "sfi_ranking.json").write_text(json.dumps(ranking, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame([{**r["fault"], **{k: v for k, v in r.items() if k not in ("fault", "source_rows")}}
                  for r in ranking]).to_csv(output_dir / "sfi_ranking.csv", index=False)
    emit("work_completed", "SFI audit complete", len(records), len(records),
         f"result={'BLOCKED' if blockers else 'PASSED'} groups={len(grouped)} seeds={len(selected)} blockers={blockers}")
    if strict and blockers:
        raise ValueError("Initial SFI audit blocks adaptive search: " + "; ".join(blockers)
                         + ". See sfi_source_manifest.json; run/audit a conventional SFI campaign first.")
    return [RegisterFault(**r["fault"]) for r in selected]
