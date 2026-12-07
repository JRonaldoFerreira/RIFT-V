"""INT8 output diagnostics and a directed search tie-breaker; no extra softmax."""
import math
import statistics
import json


def validate_output(row, required=False):
    keys = ("output_int8", "output_scale", "output_zero_point")
    if not required and not any(k in row for k in keys):
        return
    vector, scale, zero = (row.get(k) for k in keys)
    if (not isinstance(vector, list) or len(vector) != 10
            or any(type(v) is not int or not -128 <= v <= 127 for v in vector)
            or type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0
            or type(zero) is not int or not -128 <= zero <= 127):
        raise ValueError("Invalid optional INT8 output tensor/quantization.")


def output_delta(golden, faulted):
    if "output_int8" not in golden or "output_int8" not in faulted or faulted.get("status") != "ok":
        return {}
    validate_output(golden)
    validate_output(faulted)
    g, f = golden["output_int8"], faulted["output_int8"]
    if (golden["output_scale"], golden["output_zero_point"]) != (faulted["output_scale"], faulted["output_zero_point"]):
        raise ValueError("Golden/faulted output quantization differs.")
    original = golden["pred_class"]
    if type(original) is not int or not 0 <= original < 10:
        raise ValueError("Golden prediction outside output tensor.")
    scale = golden["output_scale"]
    differences = [b - a for a, b in zip(g, f)]
    margin = lambda x: x[original] - max(x[i] for i in range(10) if i != original)
    top_margin = lambda x: sorted(x, reverse=True)[0] - sorted(x, reverse=True)[1]
    changed = any(differences)
    class_changed = faulted["pred_class"] != original
    return {"output_l1_int8": sum(abs(d) for d in differences),
            "output_l2_dequantized": math.sqrt(sum(d*d for d in differences)) * scale,
            "original_class_output_delta": differences[original] * scale,
            "top1_output_delta": (max(f) - max(g)) * scale,
            "original_class_margin_delta": (margin(f) - margin(g)) * scale,
            "top1_margin_delta": (top_margin(f) - top_margin(g)) * scale,
            "output_changed": changed, "class_changed": class_changed,
            "output_changed_same_class": changed and not class_changed}


def summarize_outputs(rows):
    paired = [r for r in rows if "output_l1_int8" in r]
    if not paired:
        return {"output_paired_observations": 0}
    result = {"output_paired_observations": len(paired)}
    for name in ("output_l1_int8", "output_l2_dequantized", "original_class_output_delta", "top1_output_delta", "original_class_margin_delta", "top1_margin_delta"):
        values = [r[name] for r in paired if name in r]
        result[name + "_mean"] = statistics.mean(values) if values else None
    for name in ("output_changed", "class_changed", "output_changed_same_class"):
        result[name + "_rate"] = sum(r[name] for r in paired) / len(paired)
    return result


def targeted_output_metrics(rows, source, target, size):
    """Signed change in target-vs-best-other margin on golden-correct sources.

    The denominator is the entire eligible source set, as for integral ASR.
    Failed, unapplied and missing observations contribute zero, never a gain.
    This is a directional output signal, not a targeted-success count.
    """
    from riftv.targeted_metrics import full_application, truth
    attempts = paired = 0
    gains = []
    for row in rows:
        golden_pred = row.get("golden_pred_class_ref", row.get("golden_pred_class"))
        if row.get("label") != source or golden_pred != source:
            continue
        attempts += 1
        if (row.get("status") != "ok" or row.get("dispatched", True) is False
                or truth(row.get("inferred", False)) or not full_application(row, size)):
            continue
        if "golden_output_int8" not in row or "output_int8" not in row:
            raise ValueError("Target-margin selection requires paired golden/faulted output vectors.")
        golden = {name: row.get("golden_" + name) for name in
                  ("output_int8", "output_scale", "output_zero_point")}
        validate_output(golden, required=True)
        validate_output(row, required=True)
        if (golden["output_scale"], golden["output_zero_point"]) != (row["output_scale"], row["output_zero_point"]):
            raise ValueError("Golden/faulted output quantization differs.")
        def margin(vector):
            return vector[target] - max(v for i, v in enumerate(vector) if i != target)
        gains.append((margin(row["output_int8"]) - margin(golden["output_int8"])) * row["output_scale"])
        paired += 1
    return {"target_margin_gain_integral": math.fsum(gains) / attempts if attempts else 0.,
            "target_margin_source_pairs": paired, "target_margin_source_attempts": attempts}


def output_overhead(rows, baud):
    vectors = [r for r in rows if "output_int8" in r]
    fields = ("output_int8", "output_scale", "output_zero_point", "output_capture_us")
    encoded = [len(json.dumps({k: r[k] for k in fields if k in r}, separators=(",", ":"))) - 1 for r in vectors]
    capture = [r["output_capture_us"] for r in vectors if "output_capture_us" in r]
    return {"observed_vectors": len(vectors),
            "total_result_wire_bytes": sum(r.get("output_wire_bytes", 0) for r in vectors),
            "host_reencoded_optional_bytes": sum(encoded),
            "uart_8n1_optional_time_s_estimate": sum(encoded)*10/baud,
            "capture_us_mean": statistics.mean(capture) if capture else None,
            "snapshot_storage_bytes_nominal": 24,
            "memory_scope": "10 int8 values + enable/count + float scale + int32 zero + uint32 capture; linker padding/flash and host storage not included",
            "time_scope": "capture_us measured after Invoke; device_execution_us includes allocation and capture, excludes JSON/transport; UART time estimate excludes USB framing and host latency",
            "hil_overhead_comparison": "pending paired enabled/disabled device runs; capture samples alone do not estimate observer effect"}
