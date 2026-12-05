"""Host-only estimates using the actual sampler, partition CSV and prior artifacts."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from riftv.adaptive_sfi import sha256
from riftv.adaptive_storage import atomic_write_json
from riftv.balanced_dataset import verify_balanced
from riftv.population import ModelIntrospector, generate_register_population, stratified_sample


def partition_capacity(cfg):
    if not cfg.firmware.partitions:
        raise ValueError("Balanced profile requires an explicit firmware.partitions CSV")
    path = (cfg.firmware_src_path.parent / cfg.firmware.partitions).resolve()
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    def number(value):
        value = value.strip().lower()
        return int(value[:-1], 0) * {"k": 1024, "m": 1024**2}[value[-1]] if value[-1:] in ("k", "m") else int(value, 0)
    apps = []
    if not cfg.firmware.flash_size:
        raise ValueError("Balanced profile requires explicit firmware.flash_size")
    flash = number(cfg.firmware.flash_size.replace("MB", "M").replace("KB", "K"))
    for r in rows:
        if len(r) >= 5 and r[0].strip() and not r[0].lstrip().startswith("#") and r[1].strip() in ("app", "0"):
            offset, size = number(r[3]), number(r[4])
            if offset + size > flash:
                raise ValueError("Application partition exceeds configured Flash")
            apps.append(size)
    if len(apps) != 1:
        raise ValueError("Balanced profile requires one explicit application partition (no ambiguous OTA slot)")
    return apps[0], path


def campaign_plan(cfg, output_dir, enforce=False):
    m = verify_balanced(cfg)
    r = cfg.campaign.register
    population, _, _ = generate_register_population(ModelIntrospector(cfg.tflite_path),
        r.target_ops, r.slot_count, registers=r.registers, bits=r.bits)
    selected, strata = stratified_sample(population, cfg.sampling)
    count, images = len(selected), len(m["original_ids"])
    capacity, partitions = partition_capacity(cfg)
    baseline_path = cfg.balanced_dataset.planning_baseline_run
    baseline = cfg.resolve_path(baseline_path) if baseline_path else None
    base_bytes, seconds, golden_seconds, baseline_info = None, None, None, None
    if baseline and (baseline / "run_manifest.json").is_file() and (baseline / "firmware.bin").is_file():
        bm = json.loads((baseline / "run_manifest.json").read_text(encoding="utf-8"))
        baseline_firmware_sha256 = sha256(baseline / "firmware.bin")
        if bm.get("model_sha256") != sha256(cfg.tflite_path):
            raise ValueError("Planning baseline model identity invalid")
        declared_firmware_sha256 = bm.get("firmware_sha256")
        if declared_firmware_sha256 and declared_firmware_sha256 != baseline_firmware_sha256:
            raise ValueError("Planning baseline binary identity invalid")
        source = Path(bm["subset_npz"])
        from riftv.adaptive_validation import load_arrays
        x, _, _ = load_arrays(source)
        if bm.get("subset_sha256") != sha256(source):
            raise ValueError("Planning baseline dataset identity invalid")
        base_bytes = (baseline / "firmware.bin").stat().st_size - (x.nbytes + len(x) * 8)
        baseline_info = {"run": str(baseline), "firmware_sha256": baseline_firmware_sha256,
                         "firmware_sha256_source": "manifest" if declared_firmware_sha256 else "computed_from_legacy_manifest",
                         "binary_bytes": (baseline / "firmware.bin").stat().st_size,
                         "images": len(x), "manifest_sha256": sha256(baseline / "run_manifest.json")}
        if (baseline / "results.csv").exists():
            df = pd.read_csv(baseline / "results.csv", low_memory=False)
            if "elapsed_ms" in df:
                from riftv.targeted_metrics import truth
                physical = df[~df.get("inferred", pd.Series(False, index=df.index)).map(truth)]
                elapsed = pd.to_numeric(physical["elapsed_ms"], errors="coerce").dropna()
                seconds = float(elapsed.mean()) / 1000 if len(elapsed) else None
                baseline_info["timed_rows"] = len(elapsed)
                golden_times = pd.to_numeric(df.loc[df.get("phase") == "golden", "elapsed_ms"], errors="coerce").dropna()
                golden_seconds = float(golden_times.mean()) / 1000 if len(golden_times) else None
    def storage(n):
        data = n * (32 * 32 * 4 + 8)
        estimate = base_bytes + data if base_bytes is not None else None
        # Reserve for code changes, alignment and adaptive protocol additions.
        reserve = 256 * 1024
        return {"images": n, "static_float32_and_ids_bytes": data,
                "estimated_binary_bytes": estimate, "reserve_bytes": reserve,
                "estimated_with_reserve_bytes": estimate + reserve if estimate is not None else None,
                "fits_estimate": estimate + reserve <= capacity if estimate is not None else data + cfg.tflite_path.stat().st_size + reserve <= capacity}
    validation_images = cfg.adaptive.validation.source_samples + cfg.adaptive.validation.control_samples
    scenarios = {"sfi": storage(images), "adaptive_with_validation": storage(images + validation_images)}
    active = scenarios["adaptive_with_validation" if cfg.adaptive.enabled and cfg.adaptive.validation.enabled else "sfi"]
    pairs = count * images
    result = {"schema_version": 1, "model_sha256": sha256(cfg.tflite_path), "subset_sha256": m["subset_sha256"],
              "population_faults": len(population), "selected_faults": count,
              "selected_population_sha256": __import__("hashlib").sha256(selected.to_csv(index=False).encode()).hexdigest(),
              "images": images, "nominal_fault_image_inferences": pairs, "initial_golden_inferences": images,
              "validation_images": validation_images,
              "strata": strata.to_dict("records"), "baseline": baseline_info,
              "mean_previous_job_seconds": seconds,
              "mean_previous_golden_image_seconds": golden_seconds,
              "nominal_duration_seconds_excluding_recovery": (pairs + images) * seconds if seconds is not None else None,
              "partition_csv": str(partitions), "partition_sha256": sha256(partitions),
              "application_partition_bytes": capacity, "scenarios": scenarios,
              "active_fits_estimate": active["fits_estimate"],
              "capacity_status": "estimate; linker and actual binary-size check required before flash",
              "results_estimated_bytes": pairs * 1800,
              "results_estimate_assumption": "1800 bytes/pair for JSONL+CSV+classified CSV; additional logs/checkpoints need headroom",
              "recovery_risk": "Compatible firmware restores measured golden references and operator timings; old firmware or rejected/incomplete caches rerun the complete golden pass. Reboots/timeouts/communication still add cost",
              "recovery_scenarios_policy": "Conservative full-golden fallback; cached recovery scenarios assume an acknowledged complete snapshot",
              "cached_recovery_warmup_images_per_recovery": 1,
              "recovery_scenarios_extra_golden_inferences": {str(rate): round(pairs * rate) * images for rate in (0.001, 0.01, 0.1)},
              "recovery_scenarios_extra_golden_seconds": {str(rate): round(pairs * rate) * images * golden_seconds if golden_seconds is not None else None for rate in (0.001, 0.01, 0.1)},
              "batching": "not required if estimated and linked binary fit; never reduce class quotas automatically"}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "sfi_plan.json", result)
    if enforce and not active["fits_estimate"]:
        raise ValueError("Dataset does not fit application partition estimate. Preserve quotas; use a larger supported partition or an audited batching implementation before building.")
    return result


def check_binary_capacity(cfg):
    from riftv.builder import _pio_env_name
    capacity, _ = partition_capacity(cfg)
    binary = cfg.firmware_src_path.parent / ".pio/build" / _pio_env_name(cfg.campaign.type) / "firmware.bin"
    if not binary.is_file():
        raise FileNotFoundError("Build firmware before checking actual Flash capacity")
    if binary.stat().st_size > capacity:
        raise ValueError(f"Firmware {binary.stat().st_size} exceeds application partition {capacity}")
    return binary


def verify_prepared(cfg, output_dir):
    from riftv.headers import CAMPAIGN_HEADERS
    out = Path(output_dir)
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    if m["subset_sha256"] != sha256(cfg.subset_npz_path) or m["model_sha256"] != sha256(cfg.tflite_path):
        raise ValueError("Prepared firmware data differs from selected balanced experiment")
    if cfg._config_path and m["config_sha256"] != sha256(cfg._config_path):
        raise ValueError("Prepared YAML differs from current config")
    names = list(CAMPAIGN_HEADERS[cfg.campaign.type])
    if cfg.adaptive.enabled:
        names.append("adaptive_identity.h")
    for name in names:
        archived, installed = out / "headers" / name, cfg.firmware_src_path / name
        if not installed.is_file() or not archived.is_file() or sha256(installed) != sha256(archived):
            raise ValueError(f"Installed header differs from this prepared run: {name}; run prepare for the intended experiment")
    inputs = {str(p.relative_to(cfg.firmware_src_path)): sha256(p)
              for p in cfg.firmware_src_path.rglob("*") if p.is_file() and p.suffix in (".h", ".cc", ".cpp", ".c")}
    inputs["config"] = m["config_sha256"]
    _, partition = partition_capacity(cfg)
    inputs["partitions"] = sha256(partition)
    return __import__("hashlib").sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
