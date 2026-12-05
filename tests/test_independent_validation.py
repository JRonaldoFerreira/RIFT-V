"""Synthetic data/protocol tests; these do not claim physical fault injection."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from riftv.adaptive_campaign import AdaptiveCampaign
from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.adaptive_sfi import sha256, split_images, import_sfi
from riftv.adaptive_validation import prepare_validation, validation_data, compiled_dataset, load_arrays, image_hash
from riftv.config import ValidationConfig, load_config
from test_adaptive_campaign import CampaignMock


def enable(cfg, tmp_path, source=3, controls=4, seed=1337):
    cfg.adaptive.validation = ValidationConfig(True, str(tmp_path / f"validation_{seed}.npz"), source, controls, seed, True)
    x = np.zeros((42, 28, 28, 1), dtype=np.float32)
    for i in range(1, 42):
        x[i, i % 28, (i // 28) % 28, 0] = (i + 1) / 255
    y = np.array([1] + [1] * 21 + [0] * 10 + [2] * 10)
    pool = tmp_path / "pool.npz"
    np.savez(pool, images=x, labels=y, test_indices=np.arange(100, 142))
    prepare_validation(cfg, pool, "synthetic test pool")
    return pool


def test_selection_reproducible_configurable_and_original_sfi_unchanged(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    before = {p: sha256(p) for p in source.iterdir()}
    before[cfg.subset_npz_path] = sha256(cfg.subset_npz_path)
    split = split_images(cfg)
    enable(cfg, tmp_path)
    x, y, ids, manifest = validation_data(cfg)
    assert sum(y == 1) == 3 and sum(y != 1) == 4
    assert sum(y == 0) == sum(y == 2) == 2
    assert set(map(image_hash, x)).isdisjoint(map(image_hash, load_arrays(cfg.subset_npz_path)[0]))
    first = ids.tolist()
    cfg.adaptive.validation.subset_npz = str(tmp_path / "repeated.npz")
    prepare_validation(cfg, tmp_path / "pool.npz", "synthetic test pool")
    assert validation_data(cfg)[2].tolist() == first
    assert split_images(cfg) == split
    assert import_sfi(cfg, tmp_path / "audit", split)
    assert all(sha256(p) == digest for p, digest in before.items())
    combined, _ = compiled_dataset(cfg, tmp_path / "headers")
    cx, cy, ci = load_arrays(combined)
    assert np.array_equal(cx[:4], load_arrays(cfg.subset_npz_path)[0])
    assert cy.tolist() == [1, 0, 1, 0] + y.tolist()
    assert ci[:4].tolist() == [0, 1, 2, 3]


def test_overlap_tampering_counts_and_shortfalls_are_rejected(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    path = cfg.resolve_path(cfg.adaptive.validation.subset_npz)
    cfg.adaptive.validation.source_samples += 1
    with pytest.raises(ValueError, match="provenance"):
        validation_data(cfg)
    cfg.adaptive.validation.source_samples -= 1
    with pytest.raises(FileExistsError):
        prepare_validation(cfg, tmp_path / "pool.npz")
    x, y, ids = load_arrays(path)
    x[0] = 0  # overlaps the original fixture
    np.savez(path, images=x, labels=y, test_indices=ids)
    mp = path.with_suffix(".manifest.json")
    manifest = json.loads(mp.read_text())
    manifest["subset_sha256"] = sha256(path)
    manifest["image_sha256"] = [image_hash(img) for img in x]
    mp.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlaps"):
        validation_data(cfg)
    cfg.adaptive.validation.subset_npz = str(tmp_path / "short.npz")
    cfg.adaptive.validation.source_samples = 50
    with pytest.raises(ValueError, match="Insufficient"):
        prepare_validation(cfg, tmp_path / "pool.npz")
    assert not cfg.resolve_path(cfg.adaptive.validation.subset_npz).exists()


def test_raw_mnist_test_preprocessing_and_content_overlap(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    original = np.zeros((4, 32, 32, 1), dtype=np.float32)
    np.savez(cfg.subset_npz_path, images=original, labels=[1, 0, 1, 0], test_indices=np.arange(4))
    raw = np.zeros((30, 28, 28), dtype=np.uint8)
    for i in range(1, 30):
        raw[i, 3, 3] = i
    np.savez(tmp_path / "mnist.npz", x_test=raw, y_test=np.array([1] * 15 + [0] * 15))
    cfg.adaptive.validation = ValidationConfig(True, str(tmp_path / "raw.npz"), 4, 4)
    prepare_validation(cfg, tmp_path / "mnist.npz")
    x, _, ids, _ = validation_data(cfg)
    assert x.shape == (8, 32, 32, 1)
    assert 0 not in ids and x[:, :2].sum() == 0


class ValidationMock(CampaignMock):
    def __init__(self, cfg):
        super().__init__(cfg)
        data = validation_data(cfg)
        self.labels = [1, 0, 1, 0] + data[1].tolist()
        self.validation_hash = data[3]["subset_sha256"]

    def write(self, data):
        cmd = json.loads(data)
        if cmd["cmd"] == "capabilities":
            self.commands.append(cmd)
            self.emit(dict(event="capabilities", seq=cmd["seq"], protocol_version=1, dynamic_group=True,
                max_faults=2, scoped_golden=True, image_count=len(self.labels), model_sha256=sha256(self.cfg.tflite_path),
                subset_sha256=sha256(self.cfg.subset_npz_path), validation_sha256=self.validation_hash,
                fault_duration="transient"))
        elif cmd["cmd"] == "run_golden":
            self.commands.append(cmd)
            for i in range(cmd.get("image_start", 0), cmd.get("image_start", 0) + cmd.get("image_count", len(self.labels))):
                label = self.labels[i]
                self.emit(dict(event="result", phase="golden", image_id=i, label=label, pred_class=label, status="ok"))
            self.emit(dict(event="golden_done"))
        elif cmd["cmd"] == "run_dynamic":
            self.commands.append(cmd)
            image = cmd["img"]
            label = self.labels[image]
            self.emit(dict(event="result", seq=cmd["seq"], group_id=self.group, image_id=image,
                label=label, golden_pred_class=label, pred_class=8 if label == 1 else label,
                applied_mask=self.expected_mask, status="ok"))
            self.emit(dict(event="job_ack", seq=cmd["seq"], group_id=self.group, image_id=image))
        else:
            super().write(data)


def test_search_freezes_before_validation_and_reports_shared_firmware(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    mock = ValidationMock(cfg)
    client = DynamicClient(mock, cfg.serial)
    out = tmp_path / "campaign"
    campaign = AdaptiveCampaign(cfg, out, client)
    campaign.search()
    assert {c["img"] for c in mock.commands if c["cmd"] == "run_dynamic"} == {0, 1, 2, 3}
    frozen = (out / "best_group.json").read_bytes()
    assert not json.loads(frozen)["validation_used_for_selection"]
    campaign.evaluate()
    assert (out / "best_group.json").read_bytes() == frozen
    report = json.loads((out / "validation_report.json").read_text())
    assert report["requested"] == report["selected"] == report["golden_correct"] == {"source": 3, "control": 4}
    assert report["validation_image_ids"] == list(range(4, 11))
    assert report["selected_groups_sha256"] == sha256(out / "best_group.json")
    assert report["binary_policy"].startswith("same adaptive firmware")
    paired = json.loads((out / "paired_comparison.json").read_text())
    assert {r["evaluation_phase"] for r in paired["comparisons"]} == {"search", "validation"}
    for name in ("paired_image_comparison.csv", "paired_comparison_summary.csv", "asr_gain_by_method.svg",
                 "asr_by_method.svg", "paired_outcomes.svg", "asr_by_phase.svg", "budget_prefix_comparison.csv"):
        assert (out / name).stat().st_size > 50
    jobs = len([c for c in mock.commands if c["cmd"] == "run_dynamic"])
    AdaptiveCampaign(cfg, out, client).evaluate()
    assert len([c for c in mock.commands if c["cmd"] == "run_dynamic"]) == jobs
    with pytest.raises(ValueError, match="Validation already"):
        AdaptiveCampaign(cfg, out, client).search()


def test_changed_validation_identity_rejected(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    mock = ValidationMock(cfg)
    mock.validation_hash = "wrong"
    with pytest.raises(ProtocolError, match="validation dataset"):
        AdaptiveCampaign(cfg, tmp_path / "wrong", DynamicClient(mock, cfg.serial)).search()
    assert not any(c["cmd"] == "run_dynamic" for c in mock.commands)


def test_interrupted_final_evaluation_locks_optimization(adaptive_fixture, tmp_path, monkeypatch):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    mock = ValidationMock(cfg)
    client = DynamicClient(mock, cfg.serial)
    out = tmp_path / "interrupted"
    campaign = AdaptiveCampaign(cfg, out, client)
    campaign.search()
    def interrupted(*args):
        raise ProtocolError("synthetic interruption")
    monkeypatch.setattr(campaign, "_evaluate", interrupted)
    with pytest.raises(ProtocolError):
        campaign.evaluate()
    assert (out / "evaluation_started.json").exists() and not (out / "holdout_report.json").exists()
    with pytest.raises(ValueError, match="Validation already"):
        AdaptiveCampaign(cfg, out, client).search()


def test_validation_config_rejects_invalid_options():
    for options in ({"enabled": "true"}, {"enabled": True}, {"source_samples": 0},
                    {"control_samples": True}, {"seed": -1}, {"stratify_controls": "yes"}):
        with pytest.raises(ValueError):
            ValidationConfig(**options).validate()


def test_real_original_dataset_uses_all_100_images():
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "configs/registerfi_adaptive_com3_20261202.yaml")
    split = split_images(cfg)
    assert len(split["search"]) == 100 and "holdout" not in split
    assert "validation" not in split
    assert cfg.adaptive.max_group_evaluations == 90
    assert cfg.adaptive.exhaustive.max_group_evaluations == 793
    assert asdict(cfg.adaptive.validation)["source_samples"] == 100
