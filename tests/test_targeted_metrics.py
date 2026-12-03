from riftv.targeted_metrics import targeted_metrics


def test_crash_partial_inferred_and_wrong_golden_do_not_count_as_success():
    base = dict(label=1, golden_pred_class_ref=1, pred_class=8,
                status="ok", applied_mask=3, dispatched=True)
    rows = [
        base,
        {**base, "status": "crash", "pred_class": -1},
        {**base, "applied_mask": 1},
        {**base, "inferred": True},
        {**base, "golden_pred_class_ref": 7},
        {**base, "label": 0, "golden_pred_class_ref": 0, "pred_class": 0},
    ]
    result = targeted_metrics(rows, 1, 8, 2)
    assert result["source_attempts"] == 4
    assert result["target_successes"] == 1
    assert result["control_attempts"] == 1
    assert result["preserved"] == 1
    assert result["completed"] == 4
    assert result["full_application"] == 4
    assert result["dispatched"] == 5
    assert result["partial_application"] == 1
