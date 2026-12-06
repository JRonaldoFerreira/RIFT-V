"""Read historical artifacts only. Never dispatch firmware jobs or alter old runs."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riftv.adaptive_diagnostics import diagnostic_reports
from riftv.adaptive_search import RegisterFault, signature
from riftv.adaptive_sfi import sha256
from riftv.config import load_config
from riftv.targeted_metrics import truth
import pandas as pd


def main():
    out = ROOT / "validation/adaptive_v3_audit"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for source, target in ((3, 1), (7, 1), (4, 0)):
        name = f"adaptive_{source}_to_{target}_search_validation_v2"
        directory = ROOT / "runs" / name
        cfg = load_config(ROOT / f"configs/generated_search_validation_v2/adaptive_{source}_to_{target}.yaml")
        manifest = json.loads((directory / "manifest.json").read_text())
        state = json.loads((directory / "checkpoint.json").read_text())
        ranking = json.loads((directory / "sfi_ranking.json").read_text())
        fault = RegisterFault(**ranking[0]["fault"])
        key = signature([fault])
        score = state["cache"][key]
        old_audit = json.loads((directory / "sfi_source_manifest.json").read_text())
        source_path = Path(old_audit["source_csv"])
        if sha256(source_path) != old_audit["source_csv_sha256"]:
            raise ValueError("Archived SFI CSV changed; do not reuse its ranking.")
        static = []
        coordinates = dict(operator_index=fault.op, time_slot_index=fault.slot,
                           time_slot_count=fault.slots, register_id=fault.reg, bit_index=fault.bit)
        for chunk in pd.read_csv(source_path, chunksize=20000, low_memory=False):
            mask = chunk["phase"].eq("fault")
            for column, value in coordinates.items():
                mask &= pd.to_numeric(chunk[column], errors="coerce").eq(value)
            static.extend(chunk.loc[mask].to_dict("records"))
        static = [{**r, "dispatched": not truth(r.get("inferred", False))} for r in static
                  if not truth(r.get("inferred", False))]
        dynamic = [json.loads(line) for line in (directory / "observations.jsonl").open()
                   if json.loads(line).get("evaluation_id") == score["evaluation_id"]]
        source_manifest = old_audit["source_manifest"]
        source_log = Path(source_manifest["output_dir"]) / "results.jsonl"
        static_boot, static_profiles = None, []
        for line in source_log.open():
            event = json.loads(line)
            if event.get("event") == "boot" and static_boot is None:
                static_boot = event
            if event.get("event") == "op_profile" and not static_profiles:
                static_profiles.append(event)
            if static_boot and static_profiles:
                break
        fsig = json.dumps(ranking[0]["fault"], sort_keys=True)
        rows = [{**r, "fault_signature": fsig, "repetition": 0, "injection_path": "static_single",
                 "firmware_hash": (static_boot or {}).get("firmware_hash"),
                 "applied_mask": 1 if r.get("injection_status") == "injected" else 0} for r in static]
        rows += [{**r, "fault_signature": fsig, "repetition": 0, "injection_path": "dynamic"} for r in dynamic]
        result = diagnostic_reports(rows, out / name, {"backend": "archived_hardware_artifacts",
            "static_firmware_bin_sha256": source_manifest.get("firmware_sha256"),
            "static_boot": static_boot, "dynamic_elf_hash": manifest["firmware_hash"],
            "same_model": source_manifest["model_sha256"] == manifest["model_sha256"],
            "same_development_subset": source_manifest["subset_sha256"] == manifest["split"]["subset_sha256"],
            "independent_repetitions_available": False,
            "duration_comparability": "static artifact lacks per-image device duration; dynamic includes allocation; build identities differ"})
        result.update(sfi_best_asr=ranking[0]["asr_integral"], same_fault_adaptive_asr=score["asr_integral"],
            fault=ranking[0]["fault"], methods={m: {k: v.get(k) for k in (
                "logical_evaluations", "budget", "stop_reason", "unused_budget")} for m, v in state["summaries"].items()})
        results[name] = result
    import tflite
    model_path = ROOT / "models/lenet5_mnist_int8.tflite"
    model = tflite.Model.GetRootAsModel(model_path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    operator = graph.Operators(graph.OperatorsLength()-1)
    code = model.OperatorCodes(operator.OpcodeIndex()).BuiltinCode()
    tensor = graph.Tensors(graph.Outputs(0))
    quant = tensor.Quantization()
    results["model_output"] = {"model_sha256": sha256(model_path), "last_operator_code": code,
        "last_operator_is_softmax": code == tflite.BuiltinOperator.SOFTMAX,
        "shape": tensor.ShapeAsNumpy().tolist(), "type": int(tensor.Type()),
        "scale": quant.ScaleAsNumpy().tolist(), "zero_point": quant.ZeroPointAsNumpy().tolist(),
        "extra_softmax_applied": False}
    (out / "repository_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: {f: v.get(f) for f in ("sfi_best_asr", "same_fault_adaptive_asr", "methods")}
                      for k, v in results.items() if k != "model_output"}, indent=2))


if __name__ == "__main__":
    main()
