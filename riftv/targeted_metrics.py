"""Count directed transitions using golden-correct eligibility and real dispatches."""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Mapping


def truth(value) -> bool:
    return value is True or str(value).lower() in ("true", "1", "1.0")


def full_application(row: Mapping, size: int) -> bool:
    if size < 1:
        return False
    mask = row.get("applied_mask")
    if mask is not None:
        try:
            return int(mask) == (1 << size) - 1
        except (ValueError, TypeError, OverflowError):
            return False
    # Only the legacy SINGLE-fault importer may use this evidence.
    return size == 1 and row.get("injection_status") == "injected"


def wilson(successes: int, attempts: int) -> list[float] | None:
    """Descriptive 95% interval; not a population guarantee after selection."""
    if not attempts:
        return None
    z = 1.959963984540054
    p = successes / attempts
    den = 1 + z * z / attempts
    center = (p + z * z / (2 * attempts)) / den
    half = z * math.sqrt(p * (1 - p) / attempts + z * z / (4 * attempts**2)) / den
    return [max(0., center - half), min(1., center + half)]


def targeted_metrics(rows: Iterable[Mapping], source: int, target: int, size: int) -> dict:
    counts = Counter()
    statuses = Counter()
    for row in rows:
        counts["attempts"] += 1
        inferred = truth(row.get("inferred", False))
        dispatched = not inferred and row.get("dispatched", True) is not False
        counts["dispatched"] += dispatched
        status = row.get("status", "missing")
        statuses[str(status)] += 1
        pred = row.get("pred_class", -1)
        valid_pred = isinstance(pred, (int, float)) and math.isfinite(pred) and pred >= 0
        completed = dispatched and status == "ok" and valid_pred
        full = dispatched and full_application(row, size)
        counts["completed"] += completed
        counts["full_application"] += full
        counts["partial_application"] += dispatched and bool(row.get("applied_mask", 0)) and not full
        label = row.get("label")
        golden = row.get("golden_pred_class_ref", row.get("golden_pred_class"))
        eligible = label is not None and golden is not None and label == golden and label >= 0
        if not eligible:
            counts["ineligible"] += 1
            continue
        if label == source:
            counts["source_attempts"] += 1
            counts["source_complete"] += completed and full
            counts["target_successes"] += completed and full and pred == target
        else:
            counts["control_attempts"] += 1
            counts["preserved"] += completed and full and pred == label
    def ratio(n, d):
        return counts[n] / counts[d] if counts[d] else 0.
    keys = ("attempts", "dispatched", "completed", "full_application", "partial_application",
            "ineligible", "source_attempts", "source_complete", "target_successes",
            "control_attempts", "preserved")
    return {
        **{k: counts[k] for k in keys},
        "asr_integral": ratio("target_successes", "source_attempts"),
        "asr_conditional": ratio("target_successes", "source_complete"),
        "preservation_integral": ratio("preserved", "control_attempts"),
        "availability": ratio("completed", "dispatched"),
        "application_coverage": ratio("full_application", "dispatched"),
        "asr_wilson_descriptive": wilson(counts["target_successes"], counts["source_attempts"]),
        "statuses": dict(statuses),
    }
