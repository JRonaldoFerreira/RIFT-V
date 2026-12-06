"""Scientific independence and migration boundaries; all hardware is simulated."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from riftv.adaptive_campaign import AdaptiveCampaign
from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.adaptive_sfi import EXPERIMENT_PROTOCOL, sha256, split_images
from riftv.config import load_config
from riftv.transition_discovery import compare_experiments
from test_adaptive_campaign import CampaignMock
from test_adaptive_progress import RecordingProgress
from test_independent_validation import enable, ValidationMock


@pytest.mark.parametrize("count", [2, 7, 41])
def test_discovery_uses_entire_dataset_without_stratified_reservation(adaptive_fixture, count):
    cfg, _, _ = adaptive_fixture
    np.savez(cfg.subset_npz_path, images=np.zeros((count, 28, 28, 1), dtype=np.float32),
             labels=[1] + [0] * (count - 1), test_indices=np.arange(100, 100 + count))
    discovery = split_images(cfg)
    assert discovery["search"] == list(range(count))
    assert discovery["original_ids"] == list(range(100, 100 + count))
    assert discovery["protocol"] == EXPERIMENT_PROTOCOL
    assert not discovery["development_subset"] and "holdout" not in discovery
    assert sum(discovery["search_distribution"].values()) == count


def test_optional_development_limit_is_explicit_and_hashes_entire_dataset(adaptive_fixture):
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.search_image_ids = [1, 0]
    discovery = split_images(cfg)
    assert discovery["development_subset"] and discovery["search"] == [0, 1]
    assert len(discovery["image_sha256"]) == 4 and "holdout" not in discovery
    cfg.adaptive.search_image_ids = [0, 2]
    with pytest.raises(ValueError, match="source images and other-class controls"):
        split_images(cfg)


@pytest.mark.parametrize("section,option,value", [
    ("adaptive", "holdout_fraction", .25), ("adaptive", "holdout_fraction", 0),
    ("adaptive", "holdout_image_ids", []), ("balanced_dataset", "search_per_class", 30),
])
def test_legacy_options_never_silently_change_image_universe(adaptive_fixture, tmp_path, section, option, value):
    _, _, raw = adaptive_fixture
    raw.setdefault(section, {})[option] = value
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Migration.*NEW dataset/run paths"):
        load_config(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("artifact,payload", [
    ("manifest.json", {"context": "historical"}),
    ("dataset_split.json", {"search": [0, 1], "holdout": [2, 3]}),
    ("holdout_report.json", {"methods": {}}),
])
def test_historical_run_rejected_before_any_mutation(adaptive_fixture, tmp_path, artifact, payload):
    cfg, _, _ = adaptive_fixture
    out = tmp_path / "historical"
    out.mkdir()
    (out / artifact).write_text(json.dumps(payload), encoding="utf-8")
    (out / "observations.jsonl").write_text('historical observations\n', encoding="utf-8")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(ValueError, match="Legacy|Frozen discovery"):
        AdaptiveCampaign(cfg, out, DynamicClient(CampaignMock(cfg), cfg.serial))
    # Presentation may append its requested diagnostic log even on a rejected
    # resume. Every scientific/historical artifact must remain byte-identical.
    after = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "adaptive_progress.log"}
    assert after == before
    assert "[INTERRUPTED]" in (out / "adaptive_progress.log").read_text(encoding="utf-8")


def test_no_independent_data_means_evaluate_fails_without_inference(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    mock = CampaignMock(cfg)
    campaign = AdaptiveCampaign(cfg, tmp_path / "no_validation", DynamicClient(mock, cfg.serial), RecordingProgress("off"))
    campaign.search()
    before = len(mock.commands)
    with pytest.raises(ValueError, match="requires enabled independent validation"):
        campaign.evaluate()
    assert len(mock.commands) == before
    assert not (campaign.out / "evaluation_started.json").exists()


def test_validation_golden_never_precedes_freeze_and_durable_lock(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    out = tmp_path / "locked"

    class AuditedMock(ValidationMock):
        reset = True

        def write(self, data):
            cmd = json.loads(data)
            if cmd["cmd"] == "run_dynamic" and self.reset:
                self.commands.append(cmd)
                self.reset = False
                self.boot += 1
                self.emit({"event": "boot"})
                return
            if cmd["cmd"] == "run_golden" and cmd.get("image_start") == 4:
                lock = json.loads((out / "evaluation_started.json").read_text())
                assert lock["selected_groups_sha256"] == sha256(out / "best_group.json")
                assert (out / "selection_frozen.json").exists()
            super().write(data)

    mock = AuditedMock(cfg)
    client = DynamicClient(mock, cfg.serial)
    campaign = AdaptiveCampaign(cfg, out, client, RecordingProgress("off"))
    campaign.search()
    golden_commands = [c for c in mock.commands if c["cmd"] == "run_golden"]
    assert len(golden_commands) >= 2  # Discovery recovery also stays in discovery.
    assert all(c.get("image_start") == 0 and c["image_count"] == 4 for c in golden_commands)
    before = len(mock.commands)
    path = campaign.evaluate()
    assert path.name == "validation_report.json"
    assert {c["img"] for c in mock.commands[before:] if c["cmd"] == "run_dynamic"} == set(range(4, 11))
    assert not list(out.glob("holdout*"))
    scientific = json.loads((out / "scientific_report.json").read_text())
    metrics = pd.read_csv(out / "metrics_by_phase.csv")
    assert set(metrics.evaluation_phase) == {"search", "validation"}
    assert not any("holdout" in key for key in metrics.columns)
    assert scientific["validation_used_for_selection"] is False
    assert set(metrics.group_size) <= {1, 2}
    assert all(metrics.asr_numerator <= metrics.asr_denominator)
    assert all(metrics.availability_numerator <= metrics.availability_denominator)
    with pytest.raises(ValueError, match="Validation already started"):
        campaign.search(pilot=True)


def test_interrupted_validation_golden_still_blocks_optimization(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)

    class InterruptedGolden(ValidationMock):
        def write(self, data):
            cmd = json.loads(data)
            if cmd["cmd"] == "run_golden" and cmd.get("image_start") == 4:
                raise ProtocolError("interrupted independent golden")
            super().write(data)

    campaign = AdaptiveCampaign(cfg, tmp_path / "golden_interruption",
                               DynamicClient(InterruptedGolden(cfg), cfg.serial), RecordingProgress("off"))
    campaign.search()
    with pytest.raises(ProtocolError, match="interrupted independent golden"):
        campaign.evaluate()
    assert (campaign.out / "evaluation_started.json").exists()
    with pytest.raises(ValueError, match="Validation already started"):
        campaign.search()


def test_modified_frozen_groups_rejected_before_validation_connection(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    mock = ValidationMock(cfg)
    campaign = AdaptiveCampaign(cfg, tmp_path / "tampered", DynamicClient(mock, cfg.serial), RecordingProgress("off"))
    campaign.search()
    path = campaign.out / "best_group.json"
    frozen = json.loads(path.read_text())
    frozen["selected"]["beam"]["faults"][0]["bit"] = 1
    path.write_text(json.dumps(frozen), encoding="utf-8")
    before = len(mock.commands)
    with pytest.raises(ValueError, match="Frozen groups changed"):
        campaign.evaluate()
    assert len(mock.commands) == before


def test_old_firmware_cannot_run_validation_images_during_search(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    mock = ValidationMock(cfg)
    client = DynamicClient(mock, cfg.serial)
    original = client.handshake

    def legacy_handshake():
        result = original()
        client.capabilities.pop("scoped_golden", None)
        return result

    client.handshake = legacy_handshake
    with pytest.raises(ProtocolError, match="scoped golden"):
        AdaptiveCampaign(cfg, tmp_path / "old_firmware", client, RecordingProgress("off")).search()
    assert not any(c["cmd"] in ("run_golden", "run_dynamic") for c in mock.commands)


def test_historical_reports_read_separately_and_never_mixed(tmp_path):
    legacy, current = tmp_path / "legacy", tmp_path / "current"
    for directory, protocol in ((legacy, None), (current, EXPERIMENT_PROTOCOL)):
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps({"experiment_protocol": protocol} if protocol else {}))
        (directory / "best_group.json").write_text(json.dumps({"context": directory.name, "selected": {"beam": {}}}))
    (legacy / "holdout_report.json").write_text(json.dumps({"methods": {"beam": {}}}))
    before = {p: p.read_bytes() for p in legacy.iterdir()}
    rows = compare_experiments([legacy], tmp_path / "legacy_comparison")
    assert {r["phase"] for r in rows} == {"search", "holdout"}
    with pytest.raises(ValueError, match="separately"):
        compare_experiments([legacy, current], tmp_path / "mixed")
    assert all(p.read_bytes() == value for p, value in before.items())


def test_cli_adaptive_evaluate_dispatches_only_independent_evaluation(adaptive_fixture, tmp_path, monkeypatch, capsys):
    from riftv.cli import main
    from riftv.experiment import Experiment

    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    mock = ValidationMock(cfg)
    out = tmp_path / "cli_validation"
    campaign = AdaptiveCampaign(cfg, out, DynamicClient(mock, cfg.serial), RecordingProgress("off"))
    campaign.search()
    monkeypatch.setattr(Experiment, "adaptive_evaluate", lambda self: campaign.evaluate())
    monkeypatch.setattr(Experiment, "adaptive_search", lambda self: pytest.fail("Unexpected search"))
    monkeypatch.setattr(Experiment, "flash", lambda *a, **kw: pytest.fail("Unexpected flash"))
    monkeypatch.setattr(sys, "argv", ["riftv", str(cfg._config_path), "--step", "adaptive-evaluate", "--run-dir", str(out)])
    main()
    assert "validation_report.json" in capsys.readouterr().out
    assert not list(out.glob("holdout*"))
