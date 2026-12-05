"""Synthetic host-only methodological checks; no physical fault claims."""
import copy
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from riftv.adaptive_search import RegisterFault, GroupDomain
from riftv.adaptive_sfi import sha256, split_images, import_sfi
from riftv.adaptive_validation import prepare_validation, validation_data, image_hash, load_arrays
from riftv.balanced_dataset import prepare_balanced, verify_balanced
from riftv.config import BalancedDatasetConfig, TransitionDiscoveryConfig, ValidationConfig, load_config
from riftv.transition_discovery import (difficulty, profiles_from_observations, scan_transitions,
                                        generate_transition_configs, compare_experiments)
from riftv.sfi_plan import campaign_plan, check_binary_capacity
from riftv.sfi_storage import SfiLedger
from riftv.combinatorial_metrics import interaction_metrics


@pytest.fixture
def balanced(adaptive_fixture, tmp_path):
    cfg, source, raw = adaptive_fixture
    pool = tmp_path / "mnist.npz"
    rng = np.random.default_rng(42)
    np.savez(pool, x_test=rng.integers(0, 256, (1600, 28, 28), dtype=np.uint8),
             y_test=np.repeat(np.arange(10), 160))
    raw["model"]["subset_npz"] = str(tmp_path / "balanced.npz")
    raw["balanced_dataset"] = dict(enabled=True, input_npz=str(pool))
    raw["transition_discovery"] = dict(enabled=True)
    raw["adaptive"]["validation"] = dict(enabled=True, subset_npz=str(tmp_path / "validation.npz"))
    raw["firmware"]["partitions"] = "partitions.csv"
    raw["firmware"]["flash_size"] = "4MB"
    raw["serial"] = dict(crash_inference_threshold=0)
    project = Path(raw["firmware"]["src_dir"]).parent
    project.mkdir(exist_ok=True)
    (project / "partitions.csv").write_text("factory,app,factory,0x10000,0x3f0000,\n")
    cfg._config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(cfg._config_path)
    prepare_balanced(cfg)
    return cfg, source, pool, raw


def audited_balanced(balanced):
    cfg, source, pool, raw = balanced
    _, y, _ = load_arrays(cfg.subset_npz_path)
    records = [dict(event="result", phase="golden", fault_id=-1, image_id=i, label=int(label),
                    pred_class=int(label), status="ok") for i, label in enumerate(y)]
    for bit in (6, 7):
        for i, label in enumerate(y):
            records.append(dict(event="result", phase="fault", mode="fault", fault_model="register",
                fault_id=bit, image_id=i, label=int(label), pred_class=4 if label == 3 and i % 10 < (5 if bit == 6 else 2) else int(label),
                golden_pred_class_ref=int(label), status="ok", injection_status="injected", inferred=False,
                operator_index=3, time_slot_index=0, time_slot_count=1, register_id=16, bit_index=bit))
    for name in ("results.csv", "classified_results.csv"):
        pd.DataFrame(records).to_csv(source / name, index=False)
    m = json.loads((source / "run_manifest.json").read_text())
    m.update(subset_sha256=sha256(cfg.subset_npz_path), results_sha256=sha256(source / "results.csv"),
             classified_results_sha256=sha256(source / "classified_results.csv"))
    (source / "run_manifest.json").write_text(json.dumps(m))
    return cfg, source, pool, raw


def test_exact_balance_frozen_split_preprocessing_original_ids_and_hashes(balanced):
    cfg, _, pool, _ = balanced
    m = verify_balanced(cfg)
    x, y, ids = load_arrays(cfg.subset_npz_path)
    split = split_images(cfg)
    assert x.shape == (400, 32, 32, 1) and x.dtype == np.float32
    assert m["distribution"] == {str(i): 40 for i in range(10)}
    assert all(sum(y[split["search"]] == i) == 40 for i in range(10))
    assert len(set(map(image_hash, x))) == len(set(ids)) == 400
    with np.load(pool) as data:
        assert np.array_equal(x[:, 2:30, 2:30, 0], data["x_test"][ids].astype(np.float32) / np.float32(255))
        assert np.array_equal(y, data["y_test"][ids])
    assert not np.any(x[:, :2]) and not np.any(x[:, :, -2:])
    assert m["subset_sha256"] == sha256(cfg.subset_npz_path)
    assert m["input_pool_sha256"] == sha256(pool)
    repeated = copy.deepcopy(cfg)
    repeated.model.subset_npz = str(cfg.subset_npz_path.with_name("repeated.npz"))
    prepare_balanced(repeated)
    assert sha256(repeated.subset_npz_path) == sha256(cfg.subset_npz_path)
    repeated.balanced_dataset.seed += 1
    with pytest.raises(ValueError, match="hash/selection"):
        prepare_balanced(repeated)
    repeated.model.subset_npz = str(cfg.subset_npz_path.with_name("other_seed.npz"))
    prepare_balanced(repeated)
    assert load_arrays(repeated.subset_npz_path)[2].tolist() != ids.tolist()


def test_tampered_npz_and_split_rejected(balanced):
    cfg, _, _, _ = balanced
    path = cfg.subset_npz_path
    x, y, ids = load_arrays(path)
    x[0, 3, 3] = .123
    np.savez_compressed(path, images=x, labels=y, test_indices=ids)
    with pytest.raises(ValueError, match="hash"):
        verify_balanced(cfg)


def test_balanced_expansion_keeps_all_classes(balanced):
    cfg, _, _, _ = balanced
    cfg.model.subset_npz = str(cfg.subset_npz_path.with_name("expanded.npz"))
    cfg.balanced_dataset.images_per_class = 50
    prepare_balanced(cfg)
    assert verify_balanced(cfg)["distribution"] == {str(i): 50 for i in range(10)}


def test_balanced_discovery_refuses_hidden_limits_and_preserves_legacy_manifest(balanced):
    cfg, _, _, _ = balanced
    cfg.adaptive.search_image_ids = list(range(300))
    with pytest.raises(ValueError, match="ALL images"):
        split_images(cfg)
    cfg.adaptive.search_image_ids = []
    path = cfg.subset_npz_path.with_suffix(".manifest.json")
    manifest = json.loads(path.read_text())
    manifest.pop("protocol")
    manifest["schema_version"] = 1
    manifest["split"] = {"search": list(range(300)), "holdout": list(range(300, 400))}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    before, dataset_hash = path.read_bytes(), sha256(cfg.subset_npz_path)
    with pytest.raises(ValueError, match="Legacy balanced.*NEW dataset"):
        prepare_balanced(cfg)
    assert path.read_bytes() == before and sha256(cfg.subset_npz_path) == dataset_hash


def test_last_ten_images_per_class_contribute_to_transition_ranking(balanced, tmp_path):
    cfg, source, _, _ = audited_balanced(balanced)
    cfg.adaptive.source_class, cfg.adaptive.target_class = 3, 4
    for name in ("results.csv", "classified_results.csv"):
        frame = pd.read_csv(source / name)
        origin = (frame.label == 3) & (frame.fault_id >= 0)
        frame.loc[origin, "pred_class"] = 3
        frame.loc[origin & frame.image_id.between(150, 159), "pred_class"] = 4
        frame.to_csv(source / name, index=False)
    path = source / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(results_sha256=sha256(source / "results.csv"),
                    classified_results_sha256=sha256(source / "classified_results.csv"))
    path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "last_ten"
    profiles, _ = scan_transitions(cfg, out)
    transition = next(p for p in profiles if (p["source"], p["target"]) == (3, 4))
    assert transition["successes"] == 10 and transition["denominator"] == 40
    assert transition["best_asr"] == .25
    ranking = json.loads((out / "sfi_audit/sfi_ranking.json").read_text())
    assert all(r["target_successes"] == 10 and r["source_attempts"] == 40 for r in ranking)


@pytest.mark.parametrize("value,supported,category", [(0,True,"difficult"),(.299,True,"difficult"),
    (.3,True,"intermediate"),(.8,True,"intermediate"),(.8001,True,"intermediate_high"),
    (.8999,True,"intermediate_high"),(.9,True,"easy"),(1,True,"easy"),(.9,False,"indeterminate")])
def test_difficulty_has_no_gaps(value, supported, category):
    assert difficulty(value, supported, TransitionDiscoveryConfig()) == category


def test_90_directions_asymmetry_and_conservative_successes():
    labels = np.repeat(np.arange(10), 4)
    golden = {i: int(v) for i, v in enumerate(labels)}
    golden[0] = 2  # Wrong golden excluded from denominator.
    rows = [dict(image_id=i, label=int(v), golden_pred_class_ref=golden[i],
                 pred_class=1 if v == 0 else int(v), status="ok", applied_mask=1) for i, v in enumerate(labels)]
    rows[2]["status"] = "crash"  # Echoed target is never success.
    rows[3]["applied_mask"] = 0  # No full application.
    grouped = {RegisterFault(3, 0, 1, 16, bit): copy.deepcopy(rows) for bit in (6, 7)}
    settings = TransitionDiscoveryConfig(min_source_images=2, min_availability=.5, min_application_coverage=.3)
    from riftv.config import AdaptiveConfig
    profiles, individuals, rec, _ = profiles_from_observations(grouped, golden, labels, list(range(40)), settings, AdaptiveConfig())
    assert len(profiles) == 90
    forward = next(p for p in profiles if (p["source"], p["target"]) == (0, 1))
    reverse = next(p for p in profiles if (p["source"], p["target"]) == (1, 0))
    assert forward["successes"] == 1 and forward["denominator"] == 3
    assert forward["best_asr"] == pytest.approx(1 / 3)
    assert reverse["best_asr"] == 0
    assert forward["difficulty"] == "intermediate" and rec[0]["difficulty"] == "intermediate"
    assert forward["combinable_candidates"] == 2
    for rows in grouped.values():
        rows[1]["inferred"] = True
    profiles, individuals, _, _ = profiles_from_observations(grouped, golden, labels, list(range(40)), settings, AdaptiveConfig())
    assert all(p["difficulty"] == "indeterminate" for p in profiles)
    assert next(r for r in individuals if (r["source"], r["target"]) == (0, 1))["target_successes"] == 0


def test_scan_yaml_modes_hashes_and_compatible_400_image_search(balanced, tmp_path):
    cfg, _, _, _ = audited_balanced(balanced)
    out, generated = tmp_path / "discovery", tmp_path / "generated"
    profiles, recommendations = scan_transitions(cfg, out)
    assert len(profiles) == 90 and recommendations
    m = json.loads((out / "transition_discovery_manifest.json").read_text())
    assert m["audit_ready"] and m["golden_correct_search_by_class"] == {str(i): 40 for i in range(10)}
    assert generate_transition_configs(cfg, out, generated) == []
    paths = generate_transition_configs(cfg, out, generated, [(3, 4), (8, 1)])
    configs = list(map(load_config, paths))
    assert [(c.adaptive.source_class, c.adaptive.target_class) for c in configs] == [(3, 4), (8, 1)]
    assert configs[0].resolve_output_dir() != configs[1].resolve_output_dir()
    assert len(split_images(configs[0])["search"]) == 400
    pool = import_sfi(configs[0], tmp_path / "audit", split_images(configs[0]))
    assert GroupDomain(pool, 4).counts[2] == 1
    auto = generate_transition_configs(cfg, out, tmp_path / "auto", mode="automatic")
    assert len(auto) == cfg.transition_discovery.auto_count
    assert not json.loads((out / "transition_selection.json").read_text())["hardware_started"]
    with pytest.raises(ValueError, match="transitions"):
        generate_transition_configs(cfg, out, generated, [(3, 3)])
    (out / "transition_profiles.json").write_text("[]")
    with pytest.raises(ValueError, match="artifact"):
        generate_transition_configs(cfg, out, generated, [(3, 4)])


def test_insufficient_support_and_no_compatible_pair_are_not_recommended(balanced, tmp_path):
    cfg, _, _, _ = audited_balanced(balanced)
    cfg.transition_discovery.min_source_images = 41
    profiles, rec = scan_transitions(cfg, tmp_path / "low_support")
    assert not rec and all(p["difficulty"] == "indeterminate" for p in profiles)
    assert all(p["support_warning"] for p in profiles)


@pytest.mark.parametrize("source", [0, 3, 8, 9])
def test_independent_validation_any_source_no_leakage_and_shared_target(balanced, source):
    cfg, _, pool, _ = balanced
    cfg.adaptive.source_class, cfg.adaptive.target_class = source, (source + 1) % 10
    prepare_validation(cfg, pool)
    x, y, ids, m = validation_data(cfg)
    assert sum(y == source) == sum(y != source) == 100
    original, _, original_ids = load_arrays(cfg.subset_npz_path)
    assert set(ids).isdisjoint(original_ids)
    assert set(map(image_hash, x)).isdisjoint(map(image_hash, original))
    cfg.adaptive.target_class = (source + 2) % 10
    cfg.adaptive.validation.subset_npz = "validation.npz"  # Same file, relative spelling in a generated config.
    assert validation_data(cfg)[3]["sharing_policy"].startswith("Reused")


def test_capacity_planner_and_actual_binary_guard(balanced, tmp_path, monkeypatch):
    cfg, _, _, _ = balanced
    plan = campaign_plan(cfg, tmp_path / "plan")
    assert plan["selected_faults"] == 150  # Five 32-item operator strata; finite-population sampling.
    assert plan["nominal_fault_image_inferences"] == 150 * 400
    assert plan["application_partition_bytes"] == 0x3f0000
    assert plan["scenarios"]["sfi"]["static_float32_and_ids_bytes"] == 400 * 4104
    assert plan["scenarios"]["adaptive_with_validation"]["static_float32_and_ids_bytes"] == 600 * 4104
    cfg.adaptive.validation.source_samples = 200
    assert campaign_plan(cfg, tmp_path / "larger_validation")["scenarios"]["adaptive_with_validation"]["images"] == 700
    cfg.adaptive.validation.source_samples = 100
    binary = cfg.firmware_src_path.parent / ".pio/build/registerfi/firmware.bin"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"test")
    assert check_binary_capacity(cfg) == binary
    binary.write_bytes(b"x" * (0x3f0000 + 1))
    with pytest.raises(ValueError, match="exceeds"):
        check_binary_capacity(cfg)
    (cfg.firmware_src_path.parent / "partitions.csv").write_text("factory,app,factory,0x10000,0x100000,\n")
    with pytest.raises(ValueError, match="does not fit"):
        campaign_plan(cfg, tmp_path / "too_small", enforce=True)
    from riftv.experiment import Experiment
    monkeypatch.setattr("riftv.builder.flash", lambda *a, **k: pytest.fail("Flash must not run when capacity is insufficient"))
    with pytest.raises(ValueError, match="does not fit"):
        Experiment(cfg).flash()


def test_durable_sfi_resume_inferred_pending_integrity_and_identity(tmp_path):
    identity = {"firmware": "first", "dataset": "400", "population": "fixed"}
    ledger = SfiLedger(tmp_path, identity, [10, 20], 3)
    ledger.append(dict(event="result", phase="golden", image_id=0, pred_class=3))
    ledger.append(dict(event="result", phase="fault", fault_id=10, image_id=0, status="ok"))
    ledger.append(dict(event="result", phase="fault", fault_id=10, image_id=1, status="crash", inferred=True))
    ledger.save()
    with (tmp_path / "results.jsonl").open("ab") as f:
        f.write(b'{"event":')
    resumed = SfiLedger(tmp_path, identity, [10, 20], 3)
    assert len(resumed.pending()) == 5 and (0, 0) not in resumed.pending()
    assert (0, 1) in resumed.pending() and list(tmp_path.glob("interrupted_tail_*.bin"))
    with pytest.raises(ValueError, match="Golden changed"):
        resumed.append(dict(event="result", phase="golden", image_id=0, pred_class=4))
    with pytest.raises(ValueError, match="identity changed"):
        SfiLedger(tmp_path, {**identity, "firmware": "second"}, [10, 20], 3)
    p = tmp_path / "results.jsonl"
    p.write_bytes(p.read_bytes().replace(b'"ok"', b'"xx"'))
    with pytest.raises(ValueError, match="integrity"):
        SfiLedger(tmp_path, identity, [10, 20], 3)


def test_group_gains_compare_own_components_and_global_separately():
    def score(bits, asr):
        return dict(faults=[asdict(RegisterFault(3, 0, 1, 16, b)) for b in bits], group_size=len(bits),
            asr_integral=asr, target_successes=int(asr * 100), source_attempts=100,
            preservation_integral=.9, availability=1., application_coverage=1.)
    scores = {"best_single": score([7], .8), "component": score([6], .3),
              "component2": score([8], .4), "best_size_2": score([6, 8], .6)}
    pair = next(r for r in interaction_metrics(scores) if r["group_size"] == 2)
    assert pair["gain_over_own_components"] == pytest.approx(.2)
    assert pair["gain_over_global_search_single"] == pytest.approx(-.2)


def test_full_400_image_search_freezes_all_cardinalities_and_validates_generalization(balanced, tmp_path):
    from riftv.adaptive_campaign import AdaptiveCampaign
    from riftv.adaptive_protocol import DynamicClient
    from test_adaptive_protocol import FirmwareMock
    cfg, source, pool, _ = audited_balanced(balanced)
    for name in ("results.csv", "classified_results.csv"):
        df = pd.read_csv(source / name)
        base = df[df.fault_id == 6]
        for bit in (8, 9):
            extra = base.copy()
            extra["fault_id"], extra["bit_index"] = bit, bit
            df = pd.concat([df, extra], ignore_index=True)
        df.to_csv(source / name, index=False)
    sel = pd.read_csv(source / "selected_register_faults.csv")
    for bit in (8, 9):
        extra = sel.iloc[[0]].copy()
        extra["fault_id"], extra["bit_index"] = bit, bit
        sel = pd.concat([sel, extra], ignore_index=True)
    sel.to_csv(source / "selected_register_faults.csv", index=False)
    m = json.loads((source / "run_manifest.json").read_text())
    m.update(selected_faults_count=4, selected_faults_sha256=sha256(source / "selected_register_faults.csv"),
             results_sha256=sha256(source / "results.csv"), classified_results_sha256=sha256(source / "classified_results.csv"))
    (source / "run_manifest.json").write_text(json.dumps(m))
    cfg.adaptive.source_class, cfg.adaptive.target_class = 3, 4
    cfg.adaptive.candidate_pool_size = cfg.adaptive.max_group_size = cfg.adaptive.beam_width = 4
    cfg.adaptive.max_group_evaluations = 15
    cfg.transition_discovery.mode = "manual"
    cfg.adaptive_progress.mode = "off"
    prepare_validation(cfg, pool)
    class BalancedMock(FirmwareMock):
        def __init__(self):
            super().__init__()
            self.labels = load_arrays(cfg.subset_npz_path)[1].tolist() + validation_data(cfg)[1].tolist()
        def write(self, data):
            cmd = json.loads(data)
            if cmd["cmd"] == "capabilities":
                self.commands.append(cmd)
                self.emit(dict(event="capabilities", seq=cmd["seq"], protocol_version=1, dynamic_group=True,
                    max_faults=4, scoped_golden=True, image_count=600, model_sha256=sha256(cfg.tflite_path),
                    subset_sha256=sha256(cfg.subset_npz_path), validation_sha256=validation_data(cfg)[3]["subset_sha256"],
                    fault_duration="transient"))
            elif cmd["cmd"] == "run_golden":
                self.commands.append(cmd)
                for i in range(cmd.get("image_start", 0), cmd.get("image_start", 0) + cmd.get("image_count", len(self.labels))):
                    label = self.labels[i]
                    self.emit(dict(event="result", phase="golden", image_id=i, label=label, pred_class=label, status="ok"))
                self.emit(dict(event="golden_done"))
            elif cmd["cmd"] == "run_dynamic":
                self.commands.append(cmd)
                i, size = cmd["img"], self.expected_mask.bit_count()
                label = self.labels[i]
                success = ((i - 400) < (75 if size == 1 else 96)) if i >= 400 else (size == 1 or i % 10 != 0)
                self.emit(dict(event="result", seq=cmd["seq"], group_id=self.group, image_id=i, label=label,
                    golden_pred_class=label, pred_class=4 if label == 3 and success else label,
                    applied_mask=self.expected_mask, status="ok"))
                self.emit(dict(event="job_ack", seq=cmd["seq"], group_id=self.group, image_id=i))
            else:
                super().write(data)
    mock = BalancedMock()
    client = DynamicClient(mock, cfg.serial)
    out = tmp_path / "full_campaign"
    campaign = AdaptiveCampaign(cfg, out, client)
    campaign.search()
    frozen = json.loads((out / "best_group.json").read_text())
    assert {v["group_size"] for v in frozen["selected"].values()} == {1, 2, 3, 4}
    assert {c["img"] for c in mock.commands if c["cmd"] == "run_dynamic"} == set(split_images(cfg)["search"])
    before = sha256(out / "best_group.json")
    campaign.evaluate()
    assert sha256(out / "best_group.json") == before
    report = json.loads((out / "validation_report.json").read_text())
    assert report["methods"]["best_single"]["asr_integral"] == .75
    assert report["methods"]["best_size_2"]["asr_integral"] == .96
    assert report["golden_correct"] == {"source": 100, "control": 100}
    gains = json.loads((out / "combinatorial_gains.json").read_text())["rows"]
    assert next(r for r in gains if r["phase"] == "validation" and r["method"] == "best_size_2")["gain_over_own_components"] == pytest.approx(.21)
    rows = compare_experiments([out], tmp_path / "comparison")
    assert {r["phase"] for r in rows} == {"search", "validation"}
    assert all(r["group_size"] in (1, 2, 3, 4) for r in rows)
    with pytest.raises(ValueError, match="Validation already"):
        campaign.search()


def test_cli_host_workflow_never_opens_hardware(balanced, tmp_path, monkeypatch, capsys):
    from riftv.cli import main
    from riftv.experiment import Experiment
    cfg, _, _, _ = audited_balanced(balanced)
    monkeypatch.setattr(Experiment, "flash", lambda *args, **kwargs: pytest.fail("Unexpected flash"))
    monkeypatch.setattr(Experiment, "build", lambda *args, **kwargs: pytest.fail("Unexpected build"))
    out = tmp_path / "cli"
    monkeypatch.setattr(sys, "argv", ["riftv", str(cfg._config_path), "--run-dir", str(out),
        "--step", "balanced-dataset", "--step", "sfi-plan", "--step", "adaptive-transition-scan",
        "--step", "adaptive-transition-generate", "--generated-dir", str(tmp_path / "generated"), "--transition", "3:4"])
    main()
    assert (out / "transition_matrix.csv").is_file()
    assert (tmp_path / "generated/adaptive_3_to_4.yaml").is_file()


def test_uart_resume_dispatches_only_pending_pairs_and_checks_firmware(tmp_path, monkeypatch):
    import queue
    import riftv.uart as uart
    from riftv.config import SerialConfig
    class SerialMock:
        def __init__(self, firmware="a" * 64):
            self.queue, self.commands = queue.Queue(), []
            self.emit(dict(event="boot", firmware_hash=firmware))
        def emit(self, row):
            self.queue.put((json.dumps(row) + "\n").encode())
        @property
        def in_waiting(self):
            return 0
        def read(self, n):
            try:
                return self.queue.get(timeout=.01)
            except queue.Empty:
                return b""
        def write(self, data):
            cmd = json.loads(data)
            self.commands.append(cmd)
            if cmd["cmd"] == "run_golden":
                for i in range(3):
                    self.emit(dict(event="result", phase="golden", fault_id=-1, image_id=i, pred_class=i, label=i, status="ok"))
                self.emit(dict(event="golden_done"))
            elif cmd["cmd"] == "run_job":
                self.emit(dict(event="result", phase="fault", mode="fault", fault_model="register", fault_id=[10,20][cmd["fi"]],
                    image_id=cmd["img"], pred_class=1, status="ok", injection_status="injected"))
                self.emit(dict(event="job_ack"))
            elif cmd["cmd"] == "done":
                self.emit(dict(event="done"))
        def flush(self):
            pass
        def close(self):
            pass
    pd.DataFrame({"fault_id": [10, 20]}).to_csv(tmp_path / "selected_register_faults.csv", index=False)
    identity = {"firmware_file_elf_sha256": "a" * 64}
    ledger = SfiLedger(tmp_path, identity, [10,20], 3)
    serial = SerialMock()
    monkeypatch.setattr(uart, "_open_port_after_reset", lambda *args: serial)
    kwargs = dict(serial_cfg=SerialConfig(port="mock", crash_inference_threshold=0, job_timeout_max_s=.1),
                  jsonl_path=tmp_path / "results.jsonl", csv_path=tmp_path / "results.csv",
                  fault_count=2, image_count=3, campaign_type="register")
    uart.capture(**kwargs, ledger=ledger, stop_after=4)
    assert len(ledger.done) == 1
    serial = SerialMock()
    ledger = SfiLedger(tmp_path, identity, [10,20], 3)
    uart.capture(**kwargs, ledger=ledger)
    dispatched = [c for c in serial.commands if c["cmd"] == "run_job"]
    assert len(dispatched) == 5 and {"cmd":"run_job", "fi":0, "img":0} not in dispatched
    assert len(ledger.done) == 6 and not ledger.pending()
    serial = SerialMock("b" * 64)
    with pytest.raises(ValueError, match="firmware hash"):
        uart.capture(**kwargs, ledger=ledger)
    serial = SerialMock()
    def broken_write(_):
        raise OSError("Disconnected USB")
    serial.write = broken_write
    with pytest.raises(ValueError, match="send failed"):
        uart.capture(**kwargs, ledger=ledger)
    assert len(ledger.done) == 6


def test_no_compatible_pairs_are_not_recommended():
    from riftv.config import AdaptiveConfig
    labels = np.repeat(np.arange(10), 4)
    golden = {i: int(v) for i, v in enumerate(labels)}
    rows = [dict(image_id=i, label=int(v), golden_pred_class_ref=int(v),
                 pred_class=1 if v == 0 else int(v), status="ok", applied_mask=1) for i, v in enumerate(labels)]
    grouped = {RegisterFault(op, 0, 1, 16, 7): rows for op in (3, 4)}
    profiles, _, rec, _ = profiles_from_observations(grouped, golden, labels, list(range(40)),
        TransitionDiscoveryConfig(min_source_images=2), AdaptiveConfig())
    assert not rec and all(p["combinable_candidates"] == 0 for p in profiles)


def test_duplicate_content_cannot_satisfy_balanced_quota(balanced):
    cfg, _, pool, _ = balanced
    np.savez(pool, x_test=np.zeros((1600, 28, 28), dtype=np.uint8), y_test=np.repeat(np.arange(10), 160))
    cfg.model.subset_npz = str(cfg.subset_npz_path.with_name("duplicate_pool.npz"))
    with pytest.raises(ValueError, match="insufficient distinct images"):
        prepare_balanced(cfg)
