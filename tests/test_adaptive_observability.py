"""Startup, independent monitoring and exact pre-patch resume, without hardware."""
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import Mock

import pytest

from riftv.adaptive_campaign import AdaptiveCampaign
from riftv.adaptive_compatibility import OBSERVABILITY_BEFORE, OBSERVABILITY_AFTER
from riftv.adaptive_progress import AdaptiveProgress
from riftv.adaptive_protocol import DynamicClient
from riftv.adaptive_sfi import import_sfi, sha256, split_images
from riftv.adaptive_storage import context_digest, storage_compatible_context
from riftv.cli import main
from riftv.transition_discovery import profiles_from_observations, scan_transitions
from test_adaptive_campaign import CampaignMock
from test_adaptive_progress import RecordingProgress


def test_importing_cli_does_not_load_heavy_dependencies():
    result = subprocess.run([sys.executable, "-c",
        "import sys,riftv.cli; assert not {'numpy','pandas','riftv.experiment'} & sys.modules.keys(); "
        "from riftv import Experiment; assert Experiment.__name__ == 'Experiment'; "
        "from riftv.adaptive_campaign import AdaptiveCampaign; "
        "from riftv import targeted_metrics; assert callable(targeted_metrics)"],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_cli_announces_config_before_loading_and_closes_on_ctrl_c(adaptive_fixture, tmp_path, monkeypatch, capsys):
    cfg, _, _ = adaptive_fixture
    out = tmp_path / "init_interrupt"

    def interrupted(_):
        text = capsys.readouterr().err
        assert "Starting adaptive campaign" in text and "Loading experiment configuration" in text
        raise KeyboardInterrupt

    monkeypatch.setattr("riftv.config.load_config", interrupted)
    monkeypatch.setattr(sys, "argv", ["riftv", str(cfg._config_path), "--step", "adaptive-search",
                                     "--run-dir", str(out), "--adaptive-progress", "plain"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 130
    text = (out / "adaptive_progress.log").read_text(encoding="utf-8")
    assert "no checkpoint validated" in text and "Phase:" in text
    assert "python -m riftv.cli" in text and not (out / "checkpoint.json").exists()
    assert not any(t.name == "riftv-progress" for t in threading.enumerate())


def test_constructor_announces_split_and_cleans_up_on_ctrl_c(adaptive_fixture, tmp_path, monkeypatch):
    cfg, _, _ = adaptive_fixture
    progress = RecordingProgress(interval_s=.02)

    def interrupted(_):
        assert "Preparing discovery split" in progress.output.getvalue()
        assert "Preparing discovery split" in (tmp_path / "init/adaptive_progress.log").read_text()
        raise KeyboardInterrupt

    monkeypatch.setattr("riftv.adaptive_campaign.split_images", interrupted)
    with pytest.raises(KeyboardInterrupt):
        AdaptiveCampaign(cfg, tmp_path / "init", progress=progress)
    assert not progress._thread.is_alive()
    assert "no checkpoint validated" in progress.output.getvalue()


def test_sfi_progress_precedes_read_and_preserves_audit_and_source(adaptive_fixture, tmp_path, monkeypatch):
    import riftv.adaptive_sfi as sfi
    cfg, source, _ = adaptive_fixture
    split = split_images(cfg)
    before = {p.name: sha256(p) for p in source.iterdir()}
    baseline = import_sfi(cfg, tmp_path / "baseline", split)
    events = []
    original = sfi.pd.read_csv

    def read(path, *args, **kwargs):
        if Path(path).name == "classified_results.csv":
            assert events[-1]["phase"] == "Reading existing SFI CSV"
            assert "bytes=" in events[-1]["detail"]
        return original(path, *args, **kwargs)

    monkeypatch.setattr(sfi.pd, "read_csv", read)
    pool = import_sfi(cfg, tmp_path / "observed", split, progress=events.append)
    assert pool == baseline
    assert any(e["phase"].startswith("Verifying SHA256") for e in events)
    assert any(e["phase"] == "Processing SFI observations" and e["completed"] == 8 for e in events)
    assert "result=PASSED" in events[-1]["detail"]
    for p in (tmp_path / "baseline").iterdir():
        assert p.read_bytes() == (tmp_path / "observed" / p.name).read_bytes()
    assert before == {p.name: sha256(p) for p in source.iterdir()}


def test_all_90_transitions_and_internal_groups_have_identical_results(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    captured = {}
    split = split_images(cfg)
    import_sfi(cfg, tmp_path / "audit", split, capture=captured)
    args = (captured["grouped"], captured["golden"], split["labels"], split["search"],
            cfg.transition_discovery, cfg.adaptive)
    baseline = profiles_from_observations(*args)
    events = []
    assert profiles_from_observations(*args, progress=events.append) == baseline
    completed = [e for e in events if e["event"] == "transition_completed"]
    assert [e["completed"] for e in completed] == list(range(1, 91))
    assert len({(e["source"], e["target"]) for e in completed}) == 90
    assert any("observations/group=" in e.get("detail", "") for e in events)


def test_search_audits_sfi_only_once_and_scan_can_audit_independently(adaptive_fixture, tmp_path, monkeypatch):
    import riftv.adaptive_campaign as campaign
    import riftv.transition_discovery as transitions
    cfg, _, _ = adaptive_fixture
    cfg.transition_discovery.enabled = True
    cfg.transition_discovery.mode = "manual"
    original = campaign.import_sfi
    calls = []

    def audited(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(campaign, "import_sfi", audited)
    monkeypatch.setattr(transitions, "import_sfi", lambda *a, **k: pytest.fail("duplicate SFI import"))
    AdaptiveCampaign(cfg, tmp_path / "search", DynamicClient(CampaignMock(cfg), cfg.serial),
                     RecordingProgress("off")).search()
    assert calls == [1]
    monkeypatch.setattr(transitions, "import_sfi", audited)
    events = []
    scan_transitions(cfg, tmp_path / "scan", progress=events.append)
    assert calls == [1, 1]
    assert sum(e["event"] == "transition_completed" for e in events) == 90


@pytest.mark.parametrize("mode", ["auto", "plain", "off"])
def test_independent_heartbeat_live_log_append_and_monitor_shutdown(tmp_path, mode):
    observed = threading.Event()

    class Stream(io.StringIO):
        def write(self, value):
            result = super().write(value)
            if "[WAITING]" in value:
                observed.set()
            return result

    stream = Stream()
    progress = AdaptiveProgress(mode, .02, stream=stream)
    path = tmp_path / "adaptive_progress.log"
    if mode != "off":
        path.write_text("previous session\n", encoding="utf-8")
    try:
        progress.start(tmp_path)
        progress({"event": "work_started", "phase": "Deliberately blocked operation", "category": "INIT"})
        # No experimental events arrive while the main operation is blocked.
        if mode != "off":
            assert observed.wait(2)
            with progress._lock:
                text = path.read_text(encoding="utf-8")
            assert text.startswith("previous session\n")
            assert "[WAITING]" in text and "advancement unconfirmed" in text
            assert "last observed progress=" in text and "total unknown" in text
            assert "\x1b" not in stream.getvalue() and "\r" not in stream.getvalue()
        else:
            assert progress.callback is None and not path.exists() and not stream.getvalue()
    finally:
        progress.close()
    assert progress._thread is None or not progress._thread.is_alive()
    count = len(stream.getvalue())
    if mode == "off":
        assert not observed.wait(.01)
    assert count == len(stream.getvalue())


def test_heartbeat_during_blocking_serial_read_and_real_timeout(tmp_path):
    class Serial:
        def write(self, data):
            return len(data)

        def read(self, count):
            time.sleep(.12)
            raise TimeoutError("simulated serial timeout")

    from riftv.config import SerialConfig
    output = io.StringIO()
    progress = AdaptiveProgress("plain", .02, stream=output)
    try:
        progress.start(tmp_path)
        client = DynamicClient(Serial(), SerialConfig(), progress=progress.callback)
        with pytest.raises(TimeoutError, match="simulated serial"):
            client.handshake()
    finally:
        progress.close()
    assert "Waiting for firmware response: capabilities" in output.getvalue()
    assert "[WAITING]" in output.getvalue()
    assert not progress._thread.is_alive()


def test_ctrl_c_during_search_releases_owned_serial_and_does_not_invent_checkpoint(adaptive_fixture, tmp_path, monkeypatch):
    cfg, _, _ = adaptive_fixture
    progress = RecordingProgress()
    client = Mock()
    campaign = AdaptiveCampaign(cfg, tmp_path / "interrupted", client, progress)
    campaign.owns_client = True
    monkeypatch.setattr(campaign, "_connect", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        campaign.search()
    client.stream.close.assert_called_once()
    assert "no checkpoint validated" in progress.output.getvalue()
    assert not progress._thread.is_alive()


def test_v3_semantic_changes_reject_pre_patch_checkpoint(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    out = tmp_path / "resume"
    mock = CampaignMock(cfg)
    client = DynamicClient(mock, cfg.serial)
    AdaptiveCampaign(cfg, out, client, RecordingProgress("off")).search()
    manifest = json.loads((out / "manifest.json").read_text())
    fields = ("experiment_protocol", "yaml_sha256", "config", "split", "validation_dataset", "firmware_hash",
              "capabilities", "source", "model_sha256", "campaign", "configured_firmware",
              "host_code_sha256", "golden_identity")
    old_identity = {key: manifest[key] for key in fields}
    old_identity["host_code_sha256"] = {**manifest["host_code_sha256"],
        **{name: variants[0] for name, variants in OBSERVABILITY_BEFORE.items()}}
    old_context = context_digest(old_identity)
    manifest.update(old_identity, context=old_context)
    (out / "manifest.json").write_text(json.dumps(manifest))
    checkpoint = json.loads((out / "checkpoint.json").read_text())
    checkpoint["context"] = old_context
    before_cache = copy.deepcopy(checkpoint["cache"])
    (out / "checkpoint.json").write_text(json.dumps(checkpoint))
    before_observations = (out / "observations.jsonl").read_bytes()
    dispatched = sum(cmd["cmd"] == "run_dynamic" for cmd in mock.commands)
    progress = RecordingProgress()
    with pytest.raises(ValueError, match="context changed"):
        AdaptiveCampaign(cfg, out, client, progress).search()
    current_manifest = json.loads((out / "manifest.json").read_text())
    assert current_manifest["context"] == old_context
    assert json.loads((out / "checkpoint.json").read_text())["cache"] == before_cache
    assert (out / "observations.jsonl").read_bytes() == before_observations
    assert sum(cmd["cmd"] == "run_dynamic" for cmd in mock.commands) == dispatched
    assert not progress.validated_checkpoint


@pytest.mark.parametrize("mutation", ["config", "split", "source", "firmware_hash", "host"])
def test_observability_compatibility_rejects_other_changes(mutation):
    previous = {"host_code_sha256": {n: v[0] for n, v in OBSERVABILITY_BEFORE.items()},
                "config": {"seed": 1337}, "split": [1, 2], "source": "audited", "firmware_hash": "original"}
    previous["context"] = context_digest(previous)
    current = {k: copy.deepcopy(v) for k, v in previous.items() if k != "context"}
    current["host_code_sha256"] = {n: v[0] for n, v in OBSERVABILITY_AFTER.items()}
    assert context_digest(storage_compatible_context(current, previous)) == previous["context"]
    if mutation == "host":
        current["host_code_sha256"]["adaptive_protocol.py"] = "unreviewed change"
    else:
        current[mutation] = "changed"
    assert storage_compatible_context(current, previous) is current


def test_semantic_v3_runtime_is_not_allowlisted_as_presentation_patch():
    root = Path(__file__).resolve().parents[1] / "riftv"
    for name in ("adaptive_campaign.py", "adaptive_protocol.py", "adaptive_sfi.py"):
        assert sha256(root / name) not in OBSERVABILITY_AFTER[name]


def test_closed_terminal_keeps_live_file_log(tmp_path):
    class Closed(io.StringIO):
        def write(self, text):
            raise BrokenPipeError("reader closed")

    progress = AdaptiveProgress("plain", .02, stream=Closed())
    try:
        progress.start(tmp_path)
        progress({"event": "phase_started", "phase": "Reading existing SFI"})
        assert progress.enabled and not progress.terminal_enabled
        progress._stop.wait(.06)
        with progress._lock:
            text = (tmp_path / "adaptive_progress.log").read_text()
        assert "Reading existing SFI" in text and "[WAITING]" in text
    finally:
        progress.close()


def test_serial_poll_heartbeat_does_not_claim_observed_progress():
    from test_adaptive_progress import Clock
    clock = Clock()
    progress = RecordingProgress(clock=clock)
    initial = progress.last_progress
    clock.advance(30)
    progress({"event": "heartbeat"})
    assert progress.last_progress == initial
    progress._heartbeat()
    assert "prolonged wait" in progress.output.getvalue()
    assert "last observed progress=00:30" in progress.output.getvalue()
