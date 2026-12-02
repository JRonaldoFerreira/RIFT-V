from riftv.targeted_metrics import targeted_metrics


def test_eligibility_crash_partial_and_conditional_denominators():
    base = dict(label=1, golden_pred_class=1, pred_class=8, status="ok", applied_mask=3)
    rows = [base, {**base, "applied_mask": 1}, {**base, "status": "crash", "pred_class": -1},
            {**base, "golden_pred_class": 7},
            {**base, "label": 0, "golden_pred_class": 0, "pred_class": 0},
            {**base, "label": 2, "golden_pred_class": 2, "status": "timeout"}]
    score = targeted_metrics(rows, 1, 8, 2)
    assert score["source_attempts"] == 3
    assert score["target_successes"] == 1
    assert score["asr_integral"] == 1/3
    assert score["asr_conditional"] == 1
    assert score["preservation_integral"] == .5
    assert score["ineligible"] == 1
    assert score["availability"] == 4/6
    assert score["partial_application"] == 1


def test_inferred_or_unknown_application_never_succeeds():
    row = dict(label=1, golden_pred_class=1, pred_class=8, status="ok", injection_status="injected")
    assert targeted_metrics([row], 1, 8, 2)["target_successes"] == 0
    assert targeted_metrics([{**row, "inferred": "True", "applied_mask": 3}], 1, 8, 2)["target_successes"] == 0
