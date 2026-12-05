"""Observability regressions using deterministic search and firmware doubles."""
from dataclasses import asdict
import io
import json
import sys

import pytest
import yaml

from riftv.adaptive_campaign import AdaptiveCampaign
from riftv.adaptive_progress import AdaptiveProgress
from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.adaptive_search import AdaptiveSearch, RegisterFault, signature
from riftv.cli import main
from riftv.config import AdaptiveConfig, AdaptiveProgressConfig, ExhaustiveConfig, load_config
from riftv.experiment import Experiment
from test_adaptive_campaign import CampaignMock
from test_adaptive_protocol import FirmwareMock


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now

    def advance(self, seconds=1.):
        self.now += seconds


class RecordingProgress(AdaptiveProgress):
    def __init__(self, mode="plain", interval_s=2., **kwargs):
        self.events = []
        self.output = io.StringIO()
        super().__init__(mode, interval_s, stream=self.output, **kwargs)

    def __call__(self, event):
        self.events.append(event)
        super().__call__(event)


def faults(n=4):
    return [RegisterFault(3, 0, 1, 16, bit) for bit in range(n)]


def score(group):
    return dict(asr_integral=sum(f.bit + 1 for f in group) / 12,
                preservation_integral=1. - len(group) / 10, availability=1.,
                application_coverage=1., source_attempts=8, control_attempts=65)


def scientific(value):
    """Compare experimental content, excluding nondeterministic host durations."""
    if isinstance(value, dict):
        return {k: scientific(v) for k, v in value.items() if k != "physical_elapsed_s"}
    if isinstance(value, (list, tuple)):
        return [scientific(v) for v in value]
    return value


@pytest.mark.parametrize("method,seed", [("beam", None), ("random", 42),
                                        ("random", 2026), ("exhaustive", None)])
def test_methods_preserve_scientific_results_and_commit_before_counting(tmp_path, method, seed):
    cfg = AdaptiveConfig(max_group_size=3, max_group_evaluations=9,
                         exhaustive=ExhaustiveConfig(max_group_evaluations=11))
    observed_calls, baseline_calls = [], []
    progress = RecordingProgress()

    def observer(event):
        progress(event)
        if event["event"] == "group_completed":
            checkpoint = json.loads((tmp_path / "observed/checkpoint.json").read_text())
            state = progress.methods[event["method"]]
            assert state.completed == len(checkpoint["methods"][event["method"]])
            assert state.completed == state.physical + state.reused

    def evaluate(group, calls):
        calls.append(signature(group))
        return score(group)

    observed = AdaptiveSearch(cfg, faults(), lambda g: evaluate(g, observed_calls),
                              tmp_path / "observed", "same-context", observer)
    baseline = AdaptiveSearch(cfg, faults(), lambda g: evaluate(g, baseline_calls),
                              tmp_path / "baseline", "same-context")
    assert observed.run(method, seed) == baseline.run(method, seed)
    assert observed_calls == baseline_calls
    assert observed.methods == baseline.methods
    assert observed.cache == baseline.cache
    assert scientific(observed.events) == scientific(baseline.events)
    assert scientific(observed.summaries) == scientific(baseline.summaries)
    name = method if seed is None else f"{method}:{seed}"
    state = progress.methods[name]
    assert state.completed == len(observed.methods[name])
    assert state.finished and state.best == observed.run(method, seed)
    assert state.physical == observed.costs(name)["hardware_group_evaluations"]
    assert f"[{name.upper()}] Completed" in progress.output.getvalue()
    assert (tmp_path / "observed/search_domain.json").read_bytes() == (
        tmp_path / "baseline/search_domain.json").read_bytes()


def test_shared_cache_is_logical_work_without_physical_attempts(tmp_path):
    cfg = AdaptiveConfig(max_group_evaluations=6, random_seeds=[42, 2026],
                         exhaustive=ExhaustiveConfig(max_group_evaluations=6))
    progress = RecordingProgress()
    search = AdaptiveSearch(cfg, faults(3), score, tmp_path, "cache", progress)
    for method, seed in (("beam", None), ("random", 42), ("random", 2026), ("exhaustive", None)):
        search.run(method, seed)
        name = method if seed is None else f"{method}:{seed}"
        costs, state = search.costs(name), progress.methods[name]
        assert state.completed == costs["requested_group_evaluations"] == 6
        assert state.physical == costs["hardware_group_evaluations"]
        assert state.reused == costs["cache_reuses"]
        assert state.physical_attempts == costs["physical_group_attempts"]
    assert progress.methods["random:42"].physical == 0
    assert progress.methods["random:42"].reused == 6
    assert sum(m.physical for m in progress.methods.values()) == len(search.cache) == 6
    progress({"event": "campaign_completed"})
    assert "Logical evaluations: 24/24" in progress.output.getvalue()
    assert "Methods completed: 4/4" in progress.output.getvalue()


@pytest.mark.parametrize("method,seed", [("beam", None), ("random", 42), ("exhaustive", None)])
def test_resume_restores_committed_cache_and_interrupted_attempts(tmp_path, method, seed):
    cfg = AdaptiveConfig(max_group_size=3, max_group_evaluations=9,
                         exhaustive=ExhaustiveConfig(max_group_evaluations=11))
    calls = []
    first_progress = RecordingProgress()

    def interrupted(group):
        if len(calls) == 5:
            raise TimeoutError("simulated interrupted group")
        calls.append(signature(group))
        return score(group)

    first = AdaptiveSearch(cfg, faults(), interrupted, tmp_path, "resume", first_progress)
    with pytest.raises(TimeoutError):
        first.run(method, seed)
    name = method if seed is None else f"{method}:{seed}"
    assert first_progress.methods[name].completed == 5
    assert first_progress.methods[name].interrupted == 1
    resumed_progress = RecordingProgress()
    resumed = AdaptiveSearch(cfg, faults(), score, tmp_path, "resume", resumed_progress)
    state = resumed_progress.methods[name]
    assert state.completed == state.physical == 5
    assert state.physical_attempts == 6 and state.interrupted == 1
    assert "5/" in resumed_progress.output.getvalue()
    resumed.run(method, seed)
    assert "Resuming from evaluation 6" in resumed_progress.output.getvalue()
    assert state.completed == len(resumed.methods[name])
    assert state.physical_attempts == state.completed + 1
    assert state.interrupted == 1
    fresh = AdaptiveSearch(cfg, faults(), score, tmp_path / "fresh", "resume")
    assert fresh.run(method, seed) == resumed.run(method, seed)
    assert fresh.methods == resumed.methods
    completed_progress = RecordingProgress()
    done = AdaptiveSearch(cfg, faults(), lambda g: pytest.fail("completed search dispatched"),
                          tmp_path, "resume", completed_progress)
    done.run(method, seed)
    assert "Already completed" in completed_progress.output.getvalue()
    with pytest.raises(ValueError, match="Checkpoint"):
        AdaptiveSearch(cfg, faults(), score, tmp_path, "changed", RecordingProgress())


def test_early_stop_and_exact_compatible_domain_limits(tmp_path):
    cfg = AdaptiveConfig(max_group_evaluations=9, stop_policy="target_asr")
    progress = RecordingProgress()
    search = AdaptiveSearch(cfg, faults(), lambda g: {**score(g), "asr_integral": 1.},
                            tmp_path / "early", "early", progress)
    search.run()
    assert progress.methods["beam"].completed == 4 < 9
    assert progress.methods["beam"].finished
    assert "reason=target_asr" in progress.output.getvalue()
    assert "remaining<=0" in progress.output.getvalue()
    # Four candidates in two compatible buckets have six valid groups, not ten.
    pool = faults(2) + [RegisterFault(6, 0, 1, 16, bit) for bit in range(2)]
    limited = RecordingProgress()
    domain_search = AdaptiveSearch(AdaptiveConfig(max_group_evaluations=9), pool, score,
                                   tmp_path / "domain", "domain", limited)
    domain_search.run("exhaustive")
    assert limited.methods["exhaustive"].completed == limited.methods["exhaustive"].limit == 6


def test_eta_uses_recent_physical_samples_and_ignores_cache(tmp_path):
    clock = Clock()
    progress = RecordingProgress(clock=clock)

    def evaluate(group):
        clock.advance(10)
        return score(group)

    search = AdaptiveSearch(AdaptiveConfig(max_group_evaluations=7), faults(), evaluate,
                            tmp_path, "eta", progress)
    # Use the same monotonic clock as the physical duration instrumentation.
    from unittest.mock import patch
    with patch("riftv.adaptive_search.time.monotonic", clock):
        search.run()
        samples = list(progress.samples)
        assert samples == [10.] * 7
        search.run("random", 42)
    assert all(s == 10. for s in progress.samples)
    assert "ETA~unavailable" in progress.output.getvalue()
    assert "ETA~00:50" in progress.output.getvalue()
    assert progress._eta(progress.methods["beam"]) == 0


def test_plain_throttles_images_heartbeat_and_flushes_exceptions():
    clock = Clock()
    progress = RecordingProgress(clock=clock)
    progress({"event": "method_started", "method": "beam", "budget": 90, "limit": 90})
    progress({"event": "group_started", "method": "beam", "cardinality": 2, "cached": False})
    progress({"event": "evaluation_started", "total": 2000})
    for n in range(1, 2001):
        progress({"event": "image_completed", "completed": n, "total": 2000, "image": n,
                  "status": "ok", "partial": False, "applied_mask": 3})
    assert len(progress.output.getvalue().splitlines()) <= 6
    clock.advance(3)
    progress({"event": "heartbeat"})
    assert "images=2000/2000" in progress.output.getvalue()
    progress({"event": "recovery_started", "image": 7, "reason": "timeout"})
    assert "[RECOVERY] Starting" in progress.output.getvalue()
    progress({"event": "recovery_failed", "reason": "no fresh boot"})
    assert "[RECOVERY] FAILED" in progress.output.getvalue()
    assert "\r" not in progress.output.getvalue() and "\x1b" not in progress.output.getvalue()


def test_auto_redirect_off_and_broken_output(tmp_path):
    progress = RecordingProgress("auto")
    assert not progress.interactive
    progress({"event": "phase_started", "phase": "connecting"})
    assert "\r" not in progress.output.getvalue()
    off = RecordingProgress("off")
    assert off.callback is None
    search = AdaptiveSearch(AdaptiveConfig(max_group_evaluations=7), faults(), score,
                            tmp_path, "off", off.callback)
    search.run()
    assert not off.output.getvalue() and not off.events
    assert (tmp_path / "search_trajectory.jsonl").exists()

    class Broken(io.StringIO):
        def write(self, text):
            raise BrokenPipeError("redirect closed")

    broken = AdaptiveProgress(stream=Broken())
    broken({"event": "phase_started", "phase": "connecting"})
    assert not broken.enabled


def test_interactive_uses_carriage_return_without_ansi(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.delenv("TERM", raising=False)
    output = Terminal()
    progress = AdaptiveProgress(stream=output)
    assert progress.interactive
    progress({"event": "method_started", "method": "beam", "budget": 90, "limit": 90})
    progress.close()
    assert "\r" in output.getvalue() and "\x1b" not in output.getvalue()
    assert output.getvalue().endswith("\n")


class FailureCampaignMock(CampaignMock):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.pending_timeout = False

    def write(self, data):
        if json.loads(data)["cmd"] == "run_dynamic" and (self.reset_on_run or self.timeout_on_run):
            self.pending_timeout = self.timeout_on_run
            return FirmwareMock.write(self, data)
        return super().write(data)

    def read(self, n):
        if self.pending_timeout:
            self.pending_timeout = False
            raise TimeoutError("synthetic missing firmware reply")
        return super().read(n)


@pytest.mark.parametrize("failure", ["crash", "timeout", "partial"])
def test_campaign_images_are_validated_before_count_and_recovery_is_visible(
        adaptive_fixture, tmp_path, failure):
    cfg, _, _ = adaptive_fixture
    mock = FailureCampaignMock(cfg)
    if failure == "crash":
        mock.reset_on_run = True
    elif failure == "timeout":
        mock.timeout_on_run = True
    else:
        emit = mock.emit

        def partial(event):
            if event.get("event") == "result" and event.get("phase") != "golden":
                event = {**event, "applied_mask": 0}
            emit(event)

        mock.emit = partial

    def recover(client):
        mock.boot += 1
        client.boot_id = mock.boot
        return "test_reset"

    progress = RecordingProgress()
    out = tmp_path / failure
    client = DynamicClient(mock, cfg.serial, recovery=recover)
    AdaptiveCampaign(cfg, out, client, progress).search()
    images = [e for e in progress.events if e["event"] == "image_completed"]
    completed = [e for e in progress.events if e["event"] == "group_completed" and not e["cached"]]
    assert len(images) == 4 * len(completed) == 12
    assert [e["completed"] for e in images] == [1, 2, 3, 4] * 3
    assert "[WARNING]" in progress.output.getvalue()
    if failure in ("crash", "timeout"):
        kinds = [e["event"] for e in progress.events]
        assert kinds.index("recovery_started") < kinds.index("recovery_completed") < kinds.index("image_completed")
        assert images[0]["status"] == failure
        assert "[RECOVERY] Completed" in progress.output.getvalue()
    else:
        assert all(e["partial"] for e in images)
    assert progress.methods["beam"].completed == 3


def test_fatal_recovery_does_not_complete_or_cache_group(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    mock = FailureCampaignMock(cfg)
    mock.timeout_on_run = True
    progress = RecordingProgress()
    out = tmp_path / "fatal"
    with pytest.raises(ProtocolError, match="unavailable"):
        AdaptiveCampaign(cfg, out, DynamicClient(mock, cfg.serial), progress).search()
    assert not any(e["event"] == "group_completed" for e in progress.events)
    assert progress.methods["beam"].completed == 0
    assert progress.methods["beam"].interrupted == 1
    assert not (out / "checkpoint.json").exists()
    assert "[RECOVERY] FAILED" in progress.output.getvalue()


def test_validation_progress_and_completed_report_resume(adaptive_fixture, tmp_path):
    from test_independent_validation import enable, ValidationMock
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    out = tmp_path / "validation"
    client = DynamicClient(ValidationMock(cfg), cfg.serial)
    AdaptiveCampaign(cfg, out, client, RecordingProgress("off")).search()
    progress = RecordingProgress()
    AdaptiveCampaign(cfg, out, client, progress).evaluate()
    assert progress.methods["validation"].finished
    assert progress.methods["validation"].completed == 4  # beam/random/exhaustive/best_single
    assert sum(e["event"] == "image_completed" for e in progress.events) == 7
    assert progress.methods["validation"].physical == 1
    assert progress.methods["validation"].reused == 3
    restored = RecordingProgress()
    AdaptiveCampaign(cfg, out, client, restored).evaluate()
    assert "VALIDATION 4/4" in restored.output.getvalue()
    assert restored.methods["validation"].completed == 4
    assert not any(e["event"] == "image_completed" for e in restored.events)


def test_independent_validation_has_its_own_image_progress(adaptive_fixture, tmp_path):
    from test_independent_validation import ValidationMock, enable
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    out = tmp_path / "validation_progress"
    client = DynamicClient(ValidationMock(cfg), cfg.serial)
    progress = RecordingProgress()
    campaign = AdaptiveCampaign(cfg, out, client, progress)
    campaign.search()
    progress.events.clear()
    campaign.evaluate()
    assert set(progress.methods) == {"validation"}
    assert all(m.finished and m.completed == 4 for m in progress.methods.values())
    images = [e for e in progress.events if e["event"] == "image_completed"]
    assert len(images) == 7
    assert [e["total"] for e in images] == [7] * 7
    assert "[VALIDATION] Completed" in progress.output.getvalue()


def test_partial_validation_resumes_at_confirmed_winner(adaptive_fixture, tmp_path, monkeypatch):
    from test_independent_validation import enable, ValidationMock
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    out = tmp_path / "partial_validation"
    client = DynamicClient(ValidationMock(cfg), cfg.serial)
    campaign = AdaptiveCampaign(cfg, out, client, RecordingProgress("off"))
    campaign.search()
    # Freeze two different already-selected search groups to exercise a partial
    # phase cache. This synthetic fixture never touches physical hardware.
    path = out / "best_group.json"
    frozen = json.loads(path.read_text())
    checkpoint = json.loads((out / "checkpoint.json").read_text())
    group_scores = list(checkpoint["cache"].values())[:2]
    frozen["selected"] = {"beam": group_scores[0], "random:42": group_scores[1],
                          "best_single": group_scores[0]}
    path.write_text(json.dumps(frozen), encoding="utf-8")
    marker = out / "selection_frozen.json"
    selection = json.loads(marker.read_text())
    from riftv.adaptive_sfi import sha256
    selection["selected_groups_sha256"] = sha256(path)
    marker.write_text(json.dumps(selection), encoding="utf-8")
    original = campaign._evaluate
    calls = []

    def interrupt(group, phase):
        if calls:
            raise ProtocolError("stop during second frozen group")
        calls.append(signature(group))
        return original(group, phase)

    monkeypatch.setattr(campaign, "_evaluate", interrupt)
    with pytest.raises(ProtocolError):
        campaign.evaluate()
    progress = RecordingProgress()
    AdaptiveCampaign(cfg, out, client, progress).evaluate()
    assert "VALIDATION 1/3" in progress.output.getvalue()
    assert "Resuming from evaluation 2" in progress.output.getvalue()
    assert progress.methods["validation"].completed == 3
    assert progress.methods["validation"].physical == 2
    assert sum(e["event"] == "image_completed" for e in progress.events) == 7


def test_progress_options_do_not_change_scientific_identity(adaptive_fixture, tmp_path, monkeypatch):
    cfg, _, raw = adaptive_fixture
    scientific_config = asdict(cfg.adaptive)
    raw["adaptive_progress"] = {"mode": "plain", "interval_s": 3.5}
    path = tmp_path / "progress.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    loaded = load_config(path)
    assert asdict(loaded.adaptive) == scientific_config
    captured = []
    monkeypatch.setattr(Experiment, "adaptive_search", lambda self: captured.append(self.cfg.adaptive_progress))
    monkeypatch.setattr(sys, "argv", ["riftv", str(path), "--step", "adaptive-search",
                                     "--adaptive-progress", "off", "--adaptive-progress-interval", "1"])
    main()
    assert captured == [AdaptiveProgressConfig(mode="off", interval_s=1)]
    client = DynamicClient(CampaignMock(cfg), cfg.serial)
    out = tmp_path / "identity"
    AdaptiveCampaign(cfg, out, client, RecordingProgress("off")).search()
    context = json.loads((out / "manifest.json").read_text())["context"]
    cfg.adaptive_progress = AdaptiveProgressConfig(mode="plain", interval_s=5)
    AdaptiveCampaign(cfg, out, client, RecordingProgress()).search()
    assert json.loads((out / "manifest.json").read_text())["context"] == context


@pytest.mark.parametrize("options", [{"mode": "invalid"}, {"interval_s": 0}, {"interval_s": -1},
                                      {"interval_s": True}, {"interval_s": float("nan")},
                                      {"interval_s": float("inf")}, {"interval_s": "2"}])
def test_invalid_progress_settings(options):
    with pytest.raises(ValueError, match="adaptive_progress"):
        AdaptiveProgressConfig(**options)


def test_protocol_commands_identical_with_progress():
    commands = []
    for progress in (None, RecordingProgress()):
        mock = FirmwareMock()
        from riftv.config import SerialConfig
        client = DynamicClient(mock, SerialConfig(), progress=progress)
        client.handshake()
        client.run_golden()
        client.run_image(faults(2), 0)
        client.clear_group()
        commands.append(mock.commands)
    assert commands[0] == commands[1]
