"""Small paired single/group-path diagnostic; repetitions are never new images."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import statistics

import pandas as pd

from riftv.adaptive_search import RegisterFault
from riftv.adaptive_storage import atomic_write_json
from riftv.targeted_metrics import full_application


def diagnostic_reports(rows, output, identity):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pairs, repeated = defaultdict(dict), defaultdict(list)
    for row in rows:
        key = (row["fault_signature"], row["image_id"], row["repetition"])
        path = row["injection_path"]
        if path in pairs[key]:
            raise ValueError("Duplicate diagnostic path/image/repetition.")
        pairs[key][path] = row
        repeated[(key[0], key[1], path)].append(row)
    equivalence = []
    for (fault, image, rep), pair in sorted(pairs.items()):
        a, b = pair.get("static_single"), pair.get("dynamic")
        if a is None or b is None:
            continue
        available = [r.get("status") == "ok" for r in (a, b)]
        equivalence.append({"fault_signature": fault, "image_id": image, "repetition": rep,
            "firmware_hash": identity.get("firmware_hash"),
            "static_firmware_hash": a.get("firmware_hash"), "dynamic_firmware_hash": b.get("firmware_hash"),
            "static_available": available[0], "dynamic_available": available[1],
            "nominal_delay_comparable": all(available),
            "availability_disagreement": available[0] != available[1],
            "static_pred": a.get("pred_class"), "dynamic_pred": b.get("pred_class"),
            "classification_disagreement": a.get("pred_class") != b.get("pred_class") if all(available) else None,
            "static_full_application": full_application(a, 1),
            "dynamic_full_application": full_application(b, 1),
            "static_device_us": a.get("device_execution_us"), "dynamic_device_us": b.get("device_execution_us"),
            "static_invoke_us": a.get("device_invoke_us"), "dynamic_invoke_us": b.get("device_invoke_us"),
            "static_delay_us": a.get("delay_us"), "dynamic_delay_us": b.get("delay_us")})
        equivalence[-1]["output_vector_disagreement"] = (a["output_int8"] != b["output_int8"]
            if "output_int8" in a and "output_int8" in b else None)
    repeatability = []
    for (fault, image, path), observations in sorted(repeated.items()):
        times = [r["device_execution_us"] for r in observations if "device_execution_us" in r]
        predictions = {r["pred_class"] for r in observations if r.get("status") == "ok"}
        vectors = {tuple(r["output_int8"]) for r in observations if "output_int8" in r}
        repeatability.append({"fault_signature": fault, "image_id": image, "injection_path": path,
            "repetitions": len(observations), "independent_images": 1,
            "available": sum(r.get("status") == "ok" for r in observations),
            "full_application": sum(full_application(r, 1) for r in observations),
            "distinct_available_predictions": len(predictions),
            "distinct_output_vectors": len(vectors),
            "device_us_mean": statistics.mean(times) if times else None,
            "device_us_stdev": statistics.stdev(times) if len(times) > 1 else None})
    pd.DataFrame(equivalence).to_csv(output / "injection_equivalence.csv", index=False)
    pd.DataFrame(repeatability).to_csv(output / "repeatability_report.csv", index=False)
    report = {"identity": identity, "paired_trials": len(equivalence),
        "unique_fault_image_pairs": len({(r["fault_signature"], r["image_id"]) for r in rows}),
        "physical_dispatched": sum(r.get("dispatched", False) for r in rows),
        "observations": len(rows), "unpaired_trials": sum(len(v) != 2 for v in pairs.values()),
        "interpretation": "Classification differences alone do not prove a bug. Inspect availability, full application, delays, temporal variability and build identity separately.",
        "static_application_evidence": "single-path injection_status; dynamic uses ISR member bitmap",
        "hil_executed": identity.get("backend") == "serial"}
    report["diagnosis"] = {
        "build_identity_mismatches": sum(r.get("static_firmware_hash") != r.get("dynamic_firmware_hash") for r in equivalence),
        "nominal_delay_mismatches": sum(r["nominal_delay_comparable"]
            and r.get("static_delay_us") != r.get("dynamic_delay_us") for r in equivalence),
        "nominal_delay_unavailable_pairs": sum(not r["nominal_delay_comparable"] for r in equivalence),
        "classification_disagreements": sum(r.get("classification_disagreement") is True for r in equivalence),
        "within_path_variable_cases": sum(r["distinct_available_predictions"] > 1 for r in repeatability),
        "interpretation": "Within-path variation is compatible with timing variability; stable cross-path disagreement requires investigation. Neither identifies root cause alone. Historical SFI used another build; its ASR is not a current-build measurement."}
    atomic_write_json(output / "injection_diagnostics.json", report)
    return report


def run_diagnostic(client, faults, images, repetitions, output):
    faults, images = list(faults), list(images)
    if (type(repetitions) is not int or not 1 <= repetitions <= 100 or not faults or not images
            or len(faults) > 8 or len(images) > 20 or len(set(images)) != len(images)):
        raise ValueError("Diagnostic is limited to 1..8 faults, 1..20 unique images, 1..100 repetitions.")
    if client.capabilities.get("injection_equivalence") != 1:
        raise ValueError("Build/flash diagnostic-capable firmware first.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "diagnostic_observations.jsonl"
    if raw.exists():
        raise FileExistsError("Preserve diagnostics: choose a new output directory.")
    rows = []
    identity = {"backend": getattr(client, "diagnostic_backend", "mock"),
        "firmware_hash": client.firmware_hash, "capabilities": client.capabilities,
        "operator_profiles": getattr(client, "operator_profiles", {})}
    for fault in faults:
        fault_signature = json.dumps(asdict(fault), sort_keys=True)
        for image in images:
            if image not in client.golden:
                raise ValueError("Diagnostic image is outside the audited golden set.")
            for rep in range(repetitions):
                paths = ("static_single", "dynamic") if rep % 2 == 0 else ("dynamic", "static_single")
                for path in paths:
                    row = {**client.run_image((fault,), image, injection_path=path),
                           "injection_path": path, "repetition": rep, "fault_signature": fault_signature}
                    rows.append(row)
                    with raw.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    diagnostic_reports(rows, output, identity)
    return diagnostic_reports(rows, output, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fault", type=int, nargs=5, metavar=("OP", "SLOT", "SLOTS", "REG", "BIT"), required=True)
    parser.add_argument("--images", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    from riftv.config import load_config
    from riftv.adaptive_campaign import AdaptiveCampaign
    campaign = AdaptiveCampaign(load_config(args.config), Path(args.out))
    try:
        campaign.audit()
        campaign._connect()
        campaign.client.diagnostic_backend = "serial"
        print(run_diagnostic(campaign.client, [RegisterFault(*args.fault)], args.images,
                             args.repetitions, args.out))
    finally:
        campaign.progress.close()
        if campaign.client:
            campaign.client.stream.close()


if __name__ == "__main__":
    main()
