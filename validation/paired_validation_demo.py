"""Reproduce the requested ten-image example. Entirely SYNTHETIC; no UART."""
import json
from dataclasses import asdict
from pathlib import Path

from riftv.adaptive_search import RegisterFault, signature
from riftv.paired_comparison import export_paired


def main():
    out = Path(__file__).resolve().parent / "paired_validation_synthetic"
    out.mkdir(exist_ok=True)
    single = [RegisterFault(3, 0, 1, 16, 7)]
    pair = single + [RegisterFault(3, 0, 1, 16, 6)]
    golden = [dict(image_id=i, label=1, pred_class=1) for i in range(10)]
    observations, scores = [], {}
    for method, group, successes in (("best_single", single, {0, 1, 2, 8}), ("beam", pair, set(range(8)))):
        scores[method] = {"faults": [asdict(f) for f in group], "evaluation_id": method}
        for image in range(10):
            observations.append(dict(image_id=image, label=1, golden_pred_class=1,
                pred_class=8 if image in successes else 1, status="ok", applied_mask=(1 << len(group)) - 1,
                dispatched=True, evaluation_phase="validation", group_signature=signature(group), evaluation_id=method))
    report = export_paired(out, {"frozen": True}, {"validation": {"methods": scores, "image_ids": list(range(10))}},
                           golden, observations, 1, 8)
    manifest = {"backend": "synthetic", "hardware_evaluations": 0,
                "warning": "Assigned outcomes for a unit demonstration, not MNIST/ESP32 measurements",
                "expected": {"single_asr": .4, "group_asr": .8, "gain_pp": 40, "new": 5, "lost": 1, "net": 4}}
    (out / "simulation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "validation_report.json").write_text(json.dumps({**manifest, "methods": scores,
        "paired_example": report["comparisons"][1]}, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
