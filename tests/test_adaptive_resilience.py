"""Operational censoring and scientific reporting, with no serial hardware."""
import io
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from riftv.adaptive_campaign import AdaptiveCampaign
from riftv.adaptive_progress import AdaptiveProgress
from riftv.adaptive_protocol import CommunicationError, DynamicClient, ProtocolError
from riftv.adaptive_search import AdaptiveSearch, RegisterFault, selection_key
from riftv.config import AdaptiveConfig, CrashPolicyConfig, ExhaustiveConfig, load_config
from riftv.targeted_metrics import targeted_metrics
from test_adaptive_campaign import CampaignMock
from test_adaptive_progress import Clock, RecordingProgress, faults, score
from test_adaptive_protocol import FirmwareMock, connect, group


class Outcomes:
    def __init__(self, outcomes, clock=None):
        self.outcomes = iter(outcomes)
        self.clock = clock
        self.golden_reference = {i: (1 if i < 4 else 0,) * 2 for i in range(8)}
        self.calls = []
        self.cleared = 0

    def run_image(self, faults, image):
        self.calls.append(image)
        status = next(self.outcomes)
        if self.clock:
            self.clock.advance(2)
        label, golden = self.golden_reference[image]
        return dict(image_id=image, label=label, golden_pred_class=golden,
                    pred_class=(8 if label == 1 else label) if status == "ok" else -1,
                    status=status, boot_seen=status == "crash", confirmed_crash=status == "crash",
                    result_seen=status == "ok", job_ack_seen=status == "ok",
                    applied_mask=(1 << len(faults)) - 1 if status == "ok" else 0,
                    dispatched=True, inferred=False,
                    recovery_method="natural_boot" if status != "ok" else "none")

    def clear_group(self):
        self.cleared += 1


def evaluation(adaptive_fixture, tmp_path, outcomes, policy=None, clock=None):
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.crash_policy = policy or CrashPolicyConfig(enabled=True)
    client = Outcomes(outcomes, clock)
    progress = RecordingProgress(clock=clock)
    campaign = AdaptiveCampaign(cfg, tmp_path / "evaluation", client, progress)
    campaign.split["search"] = list(range(8))
    return campaign, client, progress


def test_two_confirmed_crashes_censor_remaining_images_and_bounds(adaptive_fixture, tmp_path):
    campaign, client, progress = evaluation(adaptive_fixture, tmp_path, ["crash"] * 8)
    result = campaign._evaluate(faults(1))
    assert client.calls == [0, 1] and client.cleared == 1
    assert not result["evaluation_completed"] and result["early_stopped"]
    assert result["stop_reason"] == "max_consecutive_confirmed_crashes"
    assert result["confirmed_crashes"] == result["dispatched"] == result["recoveries"] == 2
    assert result["not_executed"] == 6 and result["completed"] == 0
    assert result["source_attempts"] == result["control_attempts"] == 4
    assert result["asr_lower_bound"] == 0 and result["asr_upper_bound"] == .5
    assert result["preservation_upper_bound"] == 1
    assert result["search_asr"] is None and result["asr_wilson_descriptive"] is None
    assert not result["target_asr_still_possible"]
    assert result["statuses"] == {"crash": 2, "not_executed": 6}
    rows = [json.loads(s) for s in (campaign.out / "observations.jsonl").read_text().splitlines()]
    assert len(rows) == 8
    assert all(r["dispatched"] is False and r["pred_class"] is None and not r["inferred"]
               for r in rows[2:])
    assert result["by_class"]["1"]["not_executed"] == 2
    assert result["by_class"]["0"]["not_executed"] == 4
    assert "remaining images NOT EXECUTED" in progress.output.getvalue()


@pytest.mark.parametrize("filename", ["registerfi_adaptive_com3_20261202.yaml",
                                     "registerfi_adaptive_resilient_com3.yaml"])
def test_operational_yaml_stops_crashing_group_and_advances_with_checkpoint(tmp_path, monkeypatch, filename):
    """Exercise the user's actual config, without injecting an enabled policy."""
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "configs" / filename)
    assert cfg.adaptive.crash_policy.enabled
    assert cfg.serial.adaptive_golden_max_attempts == 3
    assert cfg.resolve_output_dir() != repo / "runs/adaptive_register_com3_validation90_20261203"
    monkeypatch.setattr("riftv.adaptive_campaign.split_images",
                        lambda _: {"search": list(range(8))})
    client = Outcomes(["crash", "crash"] + ["ok"] * 8)
    progress = RecordingProgress()
    campaign = AdaptiveCampaign(cfg, tmp_path, client, progress)
    pool = faults(2)
    search = AdaptiveSearch(cfg.adaptive, pool, campaign._evaluate, tmp_path, "operational-yaml",
                            progress.callback)
    search._progress_start("beam")
    failed = search._one((pool[0],), "beam")
    normal = search._one((pool[1],), "beam")
    assert failed["stop_reason"] == "max_consecutive_confirmed_crashes"
    assert failed["confirmed_crashes"] == failed["recoveries"] == failed["dispatched"] == 2
    assert failed["not_executed"] == 6 and not failed["evaluation_completed"]
    assert not failed["constraints_satisfied"]
    assert normal["evaluation_completed"] and normal["dispatched"] == 8
    assert client.calls == [0, 1] + list(range(8))
    assert len(search.methods["beam"]) == progress.methods["beam"].completed == 2
    assert search.cache[search._best(search.cache)[0]] == normal
    observations = (tmp_path / "observations.jsonl").read_bytes()
    restored = AdaptiveSearch(cfg.adaptive, pool, lambda _: pytest.fail("replayed committed group"),
                              tmp_path, "operational-yaml")
    assert restored._one((pool[0],), "beam") == failed
    assert restored._one((pool[1],), "beam") == normal
    assert (tmp_path / "observations.jsonl").read_bytes() == observations


def test_valid_result_resets_crash_streak(adaptive_fixture, tmp_path):
    campaign, client, _ = evaluation(adaptive_fixture, tmp_path,
                                    ["crash", "ok", "crash", "ok", "ok", "ok", "ok", "ok"])
    result = campaign._evaluate(faults(1))
    assert len(client.calls) == 8 and result["evaluation_completed"]
    assert result["confirmed_crashes"] == 2 and result["not_executed"] == 0
    assert result["search_asr"] == .5 and result["search_preservation"] == 1


def test_disabled_policy_preserves_full_historical_dispatch(adaptive_fixture, tmp_path):
    campaign, client, _ = evaluation(adaptive_fixture, tmp_path, ["crash"] * 8,
                                    CrashPolicyConfig(enabled=False))
    result = campaign._evaluate(faults(1))
    assert len(client.calls) == 8 and result["evaluation_completed"]
    assert result["confirmed_crashes"] == 8 and result["not_executed"] == 0


def test_all_censored_groups_are_excluded_from_independent_validation(adaptive_fixture, tmp_path):
    from test_independent_validation import enable, ValidationMock
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    cfg.adaptive.crash_policy = CrashPolicyConfig(enabled=True, max_consecutive_confirmed_crashes=1)
    mock = ValidationMock(cfg)
    original = mock.write

    def repeated_reboot(data):
        if json.loads(data)["cmd"] == "run_dynamic":
            mock.reset_on_run = True
            return FirmwareMock.write(mock, data)
        return original(data)

    mock.write = repeated_reboot
    campaign = AdaptiveCampaign(cfg, tmp_path / "all_censored", DynamicClient(mock, cfg.serial), RecordingProgress())
    campaign.search()
    frozen = json.loads((campaign.out / "best_group.json").read_text())
    assert frozen["selected"] == {}
    assert set(frozen["excluded_incomplete_methods"]) == {"beam", "random:42"}
    before = (campaign.out / "observations.jsonl").read_bytes()
    campaign.search()
    assert (campaign.out / "observations.jsonl").read_bytes() == before
    assert len([c for c in mock.commands if c["cmd"] == "run_dynamic"]) == 3
    with pytest.raises(ValueError, match="No completely evaluated winners"):
        campaign.evaluate()


@pytest.mark.parametrize("options,reason,expected", [
    ({"max_consecutive_confirmed_crashes": 8, "max_recoveries_per_group": 2}, "max_recoveries_per_group", 3),
    ({"max_consecutive_confirmed_crashes": 8, "max_consecutive_reboots": 2}, "max_consecutive_reboots", 2),
    ({"max_evaluation_s": 3}, "max_evaluation_s", 2),
])
def test_independent_operational_limits(adaptive_fixture, tmp_path, monkeypatch, options, reason, expected):
    clock = Clock()
    outcomes = (["crash", "ok", "crash"] + ["ok"] * 5 if reason == "max_recoveries_per_group"
                else ["ok"] * 8 if reason == "max_evaluation_s" else ["crash"] * 8)
    campaign, client, _ = evaluation(adaptive_fixture, tmp_path, outcomes,
                                    CrashPolicyConfig(enabled=True, **options), clock)
    monkeypatch.setattr("riftv.adaptive_campaign.time.monotonic", clock)
    result = campaign._evaluate(faults(1))
    assert result["stop_reason"] == reason and len(client.calls) == expected
    assert result["not_executed"] == 8 - expected


def test_timeout_limit_suspends_without_committing_candidate(adaptive_fixture, tmp_path):
    campaign, client, _ = evaluation(adaptive_fixture, tmp_path, ["timeout"] * 8)
    with pytest.raises(ProtocolError, match="max_communication_errors"):
        campaign._evaluate(faults(1))
    assert len(client.calls) == 2
    assert not (campaign.out / "checkpoint.json").exists()
    rows = [json.loads(s) for s in (campaign.out / "observations.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["timeout", "timeout"]


def test_incomplete_never_outranks_complete_or_triggers_target_stop(tmp_path):
    cfg = AdaptiveConfig(max_group_evaluations=3, stop_policy="target_asr")
    complete = {**score(faults(1)), "asr_integral": 0., "availability": 0., "group_size": 1}
    censored = {**complete, "asr_integral": 1., "evaluation_completed": False,
                "asr_lower_bound": 1., "early_stopped": True}
    assert selection_key(complete, cfg) > selection_key(censored, cfg)
    search = AdaptiveSearch(cfg, faults(2), lambda g: censored, tmp_path, "incomplete")
    search.run()
    assert not any(s["constraints_satisfied"] for s in search.cache.values())
    assert search.summaries["beam"]["stop_reason"] != "target_asr"
    search.run("exhaustive")
    assert not search.summaries["exhaustive"]["exhaustive_complete"]


def test_censored_checkpoint_is_reused_without_duplicate_observations(adaptive_fixture, tmp_path):
    campaign, client, _ = evaluation(adaptive_fixture, tmp_path, ["crash"] * 24)
    cfg = AdaptiveConfig(max_group_evaluations=3)
    search = AdaptiveSearch(cfg, faults(2), campaign._evaluate, campaign.out, "censored")
    search.run()
    before = (campaign.out / "observations.jsonl").read_bytes()
    restored = AdaptiveSearch(cfg, faults(2), lambda g: pytest.fail("replayed censored group"),
                              campaign.out, "censored", RecordingProgress())
    restored.run()
    restored.run("random", 42)
    assert len(client.calls) == 6
    assert (campaign.out / "observations.jsonl").read_bytes() == before
    assert len(restored.cache) == 3


@pytest.mark.parametrize("failure,status", [(OSError("USB lost"), "communication_error"),
                                           (ProtocolError("bad mask"), "protocol_error")])
def test_transport_and_protocol_failures_are_not_crashes(failure, status):
    mock = FirmwareMock()
    client = connect(mock)
    original = client._wait

    def wait(name, seq, **identity):
        if name == "result":
            raise failure
        return original(name, seq, **identity)

    client._wait = wait
    with pytest.raises(ProtocolError) as caught:
        client.run_image(group(), 0)
    assert caught.value.observation["status"] == status
    assert not caught.value.observation.get("confirmed_crash", False)
    assert len([c for c in mock.commands if c["cmd"] == "run_golden"]) == 1


def test_reboot_before_dispatch_is_not_attributed_to_inference():
    mock = FirmwareMock()
    client = connect(mock)
    write = mock.write

    def reboot(data):
        if json.loads(data)["cmd"] == "set_group":
            mock.boot += 1
            mock.emit({"event": "boot"})
        else:
            write(data)

    mock.write = reboot
    with pytest.raises(CommunicationError) as caught:
        client.run_image(group(), 0)
    assert not caught.value.observation["confirmed_crash"]
    assert not caught.value.observation["dispatched"]


def test_changed_golden_and_changed_identity_fail_recovery():
    for change in ("golden", "capabilities"):
        mock = FirmwareMock()
        client = connect(mock)
        emit = mock.emit

        def tamper(event):
            if change == "golden" and event.get("phase") == "golden":
                event = {**event, "pred_class": 9}
            if change == "capabilities" and event.get("event") == "capabilities":
                event = {**event, "model_sha256": "changed"}
            emit(event)

        mock.emit = tamper
        mock.reset_on_run = True
        with pytest.raises(ProtocolError, match="changed") as caught:
            client.run_image(group(), 0)
        assert caught.value.observation["status"] == "crash"
        assert caught.value.observation["recovery_failed"]


def test_global_budget_and_eta_are_live_during_recovery():
    clock = Clock()
    progress = RecordingProgress(clock=clock)
    progress({"event": "campaign_started", "phase": "search", "target": "ESP32-C6",
              "port": "COM3", "transport": "usb_serial_jtag", "source": 1, "target_class": 8,
              "max_size": 4, "images": 74, "domain_size": 523,
              "plan": {"beam": 90, "random:1337": 90, "random:42": 90, "random:2026": 90}})
    progress({"event": "method_started", "method": "beam", "budget": 90, "limit": 90})
    progress.samples.extend([10., 10.])
    method = progress.methods["beam"]
    assert progress._eta(method) == 900.
    progress({"event": "group_started", "method": "beam", "cardinality": 1, "cached": False})
    progress({"event": "evaluation_started", "total": 74})
    for _ in range(2):
        progress({"event": "recovery_started", "image": 1, "status": "crash", "confirmed_crash": True,
                  "reason": "confirmed reboot; application unknown"})
        progress({"event": "golden_started", "total": 300})
        clock.advance(30)
        assert progress._eta(method) is None
        progress({"event": "recovery_completed", "method": "natural_boot", "elapsed_s": 30})
    clock.advance(3)
    progress({"event": "heartbeat"})
    text = progress.output.getvalue()
    assert "0/360 of budget cap" in text and "current=1/4" in text
    assert "Crashes=2 Recoveries=2 Golden rechecks=2" in text
    assert "Group recoveries=2" in text and "unavailable - unstable execution" in text
    assert progress.recovery_s == 60
    progress({"event": "method_completed", "method": "beam", "reason": "early"})
    assert "remaining<=270" in progress.output.getvalue()


def test_phase_reports_distinguish_asr_generalization_and_preservation(adaptive_fixture, tmp_path):
    from test_independent_validation import enable, ValidationMock
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    mock = ValidationMock(cfg)
    emit = mock.emit

    def different_validation(event):
        if event.get("event") == "result" and event.get("phase") != "golden" and event.get("image_id", 0) >= 4:
            event = {**event, "pred_class": 1 if event["label"] == 1 else event["label"]}
        emit(event)

    mock.emit = different_validation
    campaign = AdaptiveCampaign(cfg, tmp_path / "phases", DynamicClient(mock, cfg.serial), RecordingProgress("off"))
    campaign.search()
    frozen = (campaign.out / "best_group.json").read_bytes()
    assert {c["img"] for c in mock.commands if c["cmd"] == "run_dynamic"} == {0, 1, 2, 3}
    campaign.evaluate()
    assert (campaign.out / "best_group.json").read_bytes() == frozen
    rows = json.loads((campaign.out / "scientific_report.json").read_text())["selected_group_generalization"]
    assert all(r["search_asr"] == 1 for r in rows if r["evaluation_phase"] == "search")
    assert all(r["validation_asr"] == 0 and r["validation_preservation"] == 1
               for r in rows if r["evaluation_phase"] == "validation")
    text = (campaign.out / "scientific_report.txt").read_text()
    assert "INDEPENDENT VALIDATION" in text and "ASR: 0/3 (0.00%)" in text


@pytest.mark.parametrize("options", [{"enabled": 1}, {"max_consecutive_confirmed_crashes": 0},
    {"max_consecutive_reboots": True}, {"max_recoveries_per_group": -1}, {"max_communication_errors": 0},
    {"max_evaluation_s": True}, {"max_evaluation_s": float("inf")}, {"max_evaluation_s": 0}])
def test_invalid_crash_policy(options):
    with pytest.raises(ValueError, match="crash_policy"):
        CrashPolicyConfig(**options).validate()


def test_historical_pilot_metrics_remain_identical():
    from pathlib import Path
    import pandas as pd
    root = Path(__file__).resolve().parents[1] / "runs/hardware_com3_pilot_20261202"
    scores = pd.read_csv(root / "scores.csv").to_dict("records")
    observations = [json.loads(s) for s in (root / "observations.jsonl").read_text().splitlines()]
    for historical in scores:
        rows = [r for r in observations if r["evaluation_id"] == historical["evaluation_id"]]
        current = targeted_metrics(rows, 1, 8, historical["group_size"])
        for key in ("asr_integral", "preservation_integral", "availability", "application_coverage",
                    "source_attempts", "control_attempts", "target_successes", "preserved", "completed"):
            assert current[key] == pytest.approx(historical[key])


def test_unknown_application_evidence_is_separate_from_application_failure():
    row = dict(label=1, golden_pred_class=1, pred_class=-1, applied_mask=0, dispatched=True)
    metrics = targeted_metrics([{**row, "status": "crash", "boot_seen": True,
                                 "result_seen": False, "job_ack_seen": False},
                                {**row, "status": "invoke_failed", "result_seen": True, "job_ack_seen": True}], 1, 8, 1)
    assert metrics["confirmed_crashes"] == 1
    assert metrics["application_failures"] == metrics["application_unknown"] == metrics["invocation_failures"] == 1


def test_pilot_has_a_two_group_budget(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    progress = RecordingProgress()
    AdaptiveCampaign(cfg, tmp_path / "pilot", DynamicClient(CampaignMock(cfg), cfg.serial), progress).search(pilot=True)
    assert progress.methods["pilot"].budget == progress.methods["pilot"].completed == 2
