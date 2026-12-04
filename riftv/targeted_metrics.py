"""Count directed transitions using golden-correct eligibility and real dispatches."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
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
    by_class = defaultdict(Counter)
    for row in rows:
        counts["attempts"] += 1
        inferred = truth(row.get("inferred", False))
        dispatched = not inferred and row.get("dispatched", True) is not False
        counts["dispatched"] += dispatched
        status = row.get("status", "missing")
        statuses[str(status)] += 1
        skipped = status == "not_executed"
        counts["not_executed"] += skipped
        counts["confirmed_crashes"] += (dispatched and status == "crash"
                                        and truth(row.get("boot_seen", False)))
        counts["timeouts"] += dispatched and status == "timeout"
        counts["communication_errors"] += status in ("communication_error", "protocol_error")
        pred = row.get("pred_class", -1)
        valid_pred = isinstance(pred, (int, float)) and math.isfinite(pred) and pred >= 0
        completed = dispatched and status == "ok" and valid_pred
        full = dispatched and full_application(row, size)
        counts["completed"] += completed
        counts["full_application"] += full
        counts["partial_application"] += dispatched and bool(row.get("applied_mask", 0)) and not full
        application_observed = (dispatched and truth(row.get("result_seen", True))
                                and truth(row.get("job_ack_seen", True)) and status in ("ok", "invoke_failed"))
        counts["application_failures"] += application_observed and not full
        counts["application_unknown"] += dispatched and not application_observed and not full
        counts["invocation_failures"] += dispatched and status == "invoke_failed"
        label = row.get("label")
        golden = row.get("golden_pred_class_ref", row.get("golden_pred_class"))
        eligible = label is not None and golden is not None and label == golden and label >= 0
        class_counts = by_class[str(label)]
        class_counts["planned"] += 1
        class_counts["dispatched"] += dispatched
        class_counts["valid_results"] += completed
        class_counts["not_executed"] += skipped
        class_counts["eligible"] += eligible
        class_counts["target_successes"] += eligible and label == source and completed and full and pred == target
        class_counts["preserved"] += eligible and label != source and completed and full and pred == label
        if not eligible:
            counts["ineligible"] += 1
            continue
        if label == source:
            counts["source_attempts"] += 1
            counts["source_not_executed"] += skipped
            counts["source_dispatched"] += dispatched
            counts["source_complete"] += completed and full
            counts["target_successes"] += completed and full and pred == target
        else:
            counts["control_attempts"] += 1
            counts["control_not_executed"] += skipped
            counts["preserved"] += completed and full and pred == label
    def ratio(n, d):
        return counts[n] / counts[d] if counts[d] else 0.
    keys = ("attempts", "dispatched", "completed", "full_application", "partial_application",
            "ineligible", "source_attempts", "source_complete", "target_successes",
            "control_attempts", "preserved", "not_executed", "confirmed_crashes", "timeouts",
            "communication_errors", "application_failures", "application_unknown", "invocation_failures", "source_not_executed",
            "control_not_executed", "source_dispatched")
    return {
        **{k: counts[k] for k in keys},
        "asr_integral": ratio("target_successes", "source_attempts"),
        "asr_conditional": ratio("target_successes", "source_complete"),
        "preservation_integral": ratio("preserved", "control_attempts"),
        "availability": ratio("completed", "dispatched"),
        "application_coverage": ratio("full_application", "dispatched"),
        "full_application_rate": ratio("full_application", "dispatched"),
        "availability_lower_bound": ratio("completed", "attempts"),
        "availability_upper_bound": ((counts["completed"] + counts["not_executed"])
                                     / counts["attempts"] if counts["attempts"] else None),
        "full_application_lower_bound": ratio("full_application", "attempts"),
        "full_application_upper_bound": ((counts["full_application"] + counts["not_executed"])
                                         / counts["attempts"] if counts["attempts"] else None),
        "asr_lower_bound": ratio("target_successes", "source_attempts"),
        "asr_upper_bound": ((counts["target_successes"] + counts["source_not_executed"])
                            / counts["source_attempts"] if counts["source_attempts"] else None),
        "preservation_lower_bound": ratio("preserved", "control_attempts"),
        "preservation_upper_bound": ((counts["preserved"] + counts["control_not_executed"])
                                     / counts["control_attempts"] if counts["control_attempts"] else None),
        "asr_wilson_descriptive": wilson(counts["target_successes"], counts["source_attempts"]),
        "statuses": dict(statuses),
        "by_class": {k: dict(v) for k, v in by_class.items()},
    }
