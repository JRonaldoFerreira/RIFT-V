import json

import pytest

from riftv.paired_comparison import compare_images, export_paired
from riftv.adaptive_search import RegisterFault, signature


def sample(n=10):
    golden = [dict(image_id=i, label=1, pred_class=1) for i in range(n)]
    def rows(success, mask):
        return [dict(image_id=i, label=1, golden_pred_class=1, pred_class=8 if i in success else 1,
                     status="ok", applied_mask=mask, dispatched=True) for i in range(n)]
    return golden, rows({0, 1, 2, 8}, 1), rows(set(range(8)), 3)


def compare(golden, baseline, group, source=1, target=8):
    return compare_images(golden, baseline, group, source, target, 1, 2, "validation", "beam", "single", "pair")


def test_required_ten_image_example():
    images, score = compare(*sample())
    assert score["baseline_asr"] == .4 and score["group_asr"] == .8
    assert score["delta_asr"] == .4 and score["delta_asr_percentage_points"] == 40
    assert [score[k] for k in ("shared_successes", "new_successes", "lost_successes", "shared_failures")] == [3, 5, 1, 1]
    assert score["net_expansion"] == 4
    assert score["expansion_rate"] == pytest.approx(5/6)
    assert score["success_retention"] == .75 and score["relative_asr"] == 2
    assert score["mcnemar_exact_p"] == pytest.approx(.21875)
    assert score["discordant_pairs"] == 6
    assert score["delta_asr_ci95_paired"] == compare(*sample())[1]["delta_asr_ci95_paired"]
    assert len(images) == 10


def test_zero_denominators_and_insufficient_pairs():
    golden, baseline, group = sample(2)
    for r in baseline + group:
        r["pred_class"] = 1
    _, result = compare(golden, baseline, group)
    assert result["relative_asr"] is None and result["success_retention"] is None
    assert result["mcnemar_exact_p"] is None and result["delta_asr_ci95_paired"] is None
    assert result["undefined_metrics"]
    for r in baseline + group:
        r["pred_class"] = 8
    _, result = compare(golden, baseline, group)
    assert result["expansion_rate"] is None
    _, empty = compare([], [], [])
    assert empty["baseline_asr"] is None and empty["delta_asr"] is None
    json.dumps(empty, allow_nan=False)


def test_crash_timeout_partial_missing_and_incomplete_are_distinct():
    golden, baseline, group = sample()
    group[0].update(status="crash", result_seen=False, job_ack_seen=False)
    group[1].update(status="timeout", result_seen=False, job_ack_seen=False)
    group[2]["applied_mask"] = 1
    group[3].update(status="protocol_error")
    group[4]["job_ack_seen"] = False
    group = [r for r in group if r["image_id"] != 5]
    images, result = compare(golden, baseline, group)
    assert result["eligible_source_images"] == 10
    assert result["paired_source_images"] == 7 and result["unavailable_pairs"] == 3
    assert [r["compared_status"] for r in images[:6]] == ["crash", "timeout", "ok", "incomplete", "incomplete", "missing"]
    assert all(images[i]["paired_category"] == "lost_successes" for i in (0, 1, 2))
    assert images[3]["compared_success"] is None and images[0]["compared_success"] is False
    assert result["baseline_asr"] == pytest.approx(4/7)


def test_authoritative_golden_eligibility_and_control_differences():
    golden, baseline, group = sample()
    golden[9]["pred_class"] = 0  # ineligible, excluded for both groups
    for rows in (baseline, group):
        rows.append(dict(image_id=10, label=0, golden_pred_class=0, pred_class=0, status="ok", applied_mask=1))
    golden.append(dict(image_id=10, label=0, pred_class=0))
    images, result = compare(golden, baseline, group)
    assert len(images) == 9 and result["eligible_source_images"] == 9
    assert result["delta_preservation_integral"] == -1
    assert result["paired_control_images"] == 1
    group[0]["label"] = 2
    with pytest.raises(ValueError, match="golden"):
        compare(golden, baseline, group)


def test_export_uses_committed_evaluations_and_writes_all_artifacts(tmp_path):
    golden, baseline, group = sample()
    f = RegisterFault(3, 0, 1, 16, 7)
    single, pair = [f], [f, RegisterFault(3, 0, 1, 16, 6)]
    from dataclasses import asdict
    scores = {"best_single": {"faults": [asdict(x) for x in single], "evaluation_id": "s"},
              "beam": {"faults": [asdict(x) for x in pair], "evaluation_id": "p"}}
    observations = []
    for rows, faults, eid in ((baseline, single, "s"), (group, pair, "p")):
        observations += [dict(r, evaluation_phase="validation", group_signature=signature(faults), evaluation_id=eid) for r in rows]
    observations.append(dict(observations[-1], evaluation_id="interrupted_retry"))
    report = export_paired(tmp_path, {"frozen": True}, {"validation": {"methods": scores, "image_ids": list(range(10))}},
                           golden, observations, 1, 8)
    assert report["comparisons"][1]["delta_asr"] == .4
    for path in tmp_path.glob("*.svg"):
        import xml.etree.ElementTree as ET
        ET.parse(path)
        assert "8/10" in path.read_text() or "4/10" in path.read_text() or "5/10" in path.read_text()
    assert len(list(tmp_path.glob("*.svg"))) == 4
    assert "40.00 pp" in (tmp_path / "asr_gain_by_method.svg").read_text()
    assert (tmp_path / "paired_image_comparison.csv").exists()
