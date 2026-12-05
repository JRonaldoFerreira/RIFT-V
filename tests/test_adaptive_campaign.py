import json
from dataclasses import replace
from pathlib import Path

import pytest

from riftv.adaptive_campaign import AdaptiveCampaign
from riftv.adaptive_protocol import DynamicClient
from riftv.adaptive_sfi import sha256
from riftv.config import load_config
from riftv.experiment import Experiment
from test_adaptive_protocol import FirmwareMock


def test_classified_sfi_hash_is_recorded_for_adaptive_provenance(adaptive_fixture, tmp_path, monkeypatch):
    cfg, _, _ = adaptive_fixture
    exp = Experiment(cfg)
    exp.out_dir = tmp_path
    (tmp_path / "results.csv").write_text("raw\n", encoding="utf-8")
    (tmp_path / "run_manifest.json").write_text("{}", encoding="utf-8")

    def classify(_source, target):
        target.write_text("classified\n", encoding="utf-8")

    monkeypatch.setattr("riftv.experiment.classify_results", classify)
    result = exp.analyze()
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["classified_results_sha256"] == sha256(result)


class CampaignMock(FirmwareMock):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def write(self, data):
        cmd = json.loads(data)
        if cmd["cmd"] == "capabilities":
            self.commands.append(cmd)
            self.emit(dict(event="capabilities", seq=cmd["seq"], protocol_version=1, dynamic_group=True,
                           max_faults=2, image_count=4, model_sha256=sha256(self.cfg.tflite_path),
                           subset_sha256=sha256(self.cfg.subset_npz_path), fault_duration="transient"))
        elif cmd["cmd"] == "run_golden":
            self.commands.append(cmd)
            for image, label in enumerate([1, 0, 1, 0]):
                self.emit(dict(event="result", phase="golden", image_id=image, label=label, pred_class=label, status="ok"))
            self.emit(dict(event="golden_done"))
        elif cmd["cmd"] == "run_dynamic":
            self.commands.append(cmd)
            image = cmd["img"]
            label = 1 if image % 2 == 0 else 0
            self.emit(dict(event="result", seq=cmd["seq"], group_id=self.group, image_id=image,
                           label=label, golden_pred_class=label, pred_class=8 if label else 0,
                           applied_mask=self.expected_mask, status="ok"))
            self.emit(dict(event="job_ack", seq=cmd["seq"], group_id=self.group, image_id=image))
        else:
            super().write(data)


def test_search_resume_frozen_independent_validation(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    from test_independent_validation import enable, ValidationMock
    enable(cfg, tmp_path)
    mock = ValidationMock(cfg)
    client = DynamicClient(mock, cfg.serial)
    out = tmp_path / "session"
    campaign = AdaptiveCampaign(cfg, out, client)
    campaign.search()
    dispatched = [c for c in mock.commands if c["cmd"] == "run_dynamic"]
    assert {c["img"] for c in dispatched} == {0, 1, 2, 3}
    assert len(dispatched) == 12  # two singles plus pair; comparisons use cache
    assert json.loads((out / "comparison.json").read_text())["dispatched_inferences"] == 12
    frozen = json.loads((out / "best_group.json").read_text())
    assert not frozen["validation_used_for_selection"]
    assert not json.loads((out / "manifest.json").read_text())["hil_executed"]
    AdaptiveCampaign(cfg, out, client).search()
    assert len([c for c in mock.commands if c["cmd"] == "run_dynamic"]) == 12
    report = AdaptiveCampaign(cfg, out, client).evaluate()
    held = json.loads(report.read_text())
    assert held["validation_image_ids"] == list(range(4, 11))
    assert held["methods"]["beam"]["asr_integral"] == 1
    assert {c["img"] for c in mock.commands if c["cmd"] == "run_dynamic"} == set(range(11))
    with pytest.raises(ValueError, match="Validation already"):
        AdaptiveCampaign(cfg, out, client).search()


@pytest.mark.parametrize("campaign_type", ["register", "memory", "hybrid"])
def test_legacy_yaml_prepare_keeps_statistical_mode_and_isolates_generated_headers(tmp_path, campaign_type):
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "configs" / ("hybrid_campaign.yaml" if campaign_type == "hybrid"
                                         else f"{campaign_type}fi_example.yaml"))
    assert not cfg.adaptive.enabled
    # Existing tests expect mnist_subset.npz which is not shipped. Exercise the
    # real pipeline with a shipped subset and isolated firmware destination.
    cfg.model = replace(cfg.model, tflite=str(repo / "models/lenet5_mnist_int8.tflite"),
                        subset_npz=str(repo / "models/mnist_100_subset_microfi_like_10_subset.npz"))
    destination = tmp_path / "firmware"
    destination.mkdir()
    cfg.firmware = replace(cfg.firmware, src_dir=str(destination))
    cfg.sampling.margin = .4
    # This regression checks real mode/header isolation. Convolution weights
    # exercise the same pipeline with bounded RAM on small Windows hosts.
    if cfg.campaign.memory:
        cfg.campaign.memory = replace(cfg.campaign.memory, target_ops=["CONV_2D"])
    exp = Experiment(cfg)
    exp.out_dir = tmp_path / "run"
    artifacts = exp.prepare()
    assert artifacts.selected_csv.exists()
    assert not (destination / "adaptive_identity.h").exists()
    manifest = json.loads((exp.out_dir / "run_manifest.json").read_text())
    assert not manifest["adaptive_enabled"]
    assert manifest["model_sha256"] == sha256(cfg.tflite_path)
    assert manifest["config_sha256"]


def test_adaptive_prepare_and_build_flags_are_opt_in(adaptive_fixture, tmp_path):
    from riftv.builder import _generate_ini, _context_fingerprint
    cfg, _, _ = adaptive_fixture
    cfg.firmware_src_path.mkdir()
    exp = Experiment(cfg)
    exp.out_dir = tmp_path / "prepared"
    exp.prepare()
    identity = (cfg.firmware_src_path / "adaptive_identity.h").read_text()
    assert sha256(cfg.tflite_path) in identity and sha256(cfg.subset_npz_path) in identity
    project = tmp_path / "project"
    project.mkdir()
    adaptive_ini = _generate_ini(cfg, project, "registerfi").read_text()
    fingerprint = _context_fingerprint(cfg, "registerfi")
    assert "-DFI_DYNAMIC_GROUP=1" in adaptive_ini and "-DMULTI_FI_MAX_COUNT=2" in adaptive_ini
    cfg.adaptive.enabled = False
    assert "FI_DYNAMIC_GROUP" not in _generate_ini(cfg, project, "registerfi").read_text()
    assert fingerprint != _context_fingerprint(cfg, "registerfi")


def test_builder_passes_sdkconfig_chain_as_one_cmake_argument(adaptive_fixture, tmp_path):
    import shlex
    from riftv.builder import _generate_ini
    cfg, _, _ = adaptive_fixture
    project = tmp_path / "project with spaces"
    project.mkdir()
    base = project / "sdkconfig.defaults"
    base.write_text("CONFIG_ESP_TIMER_SUPPORTS_ISR_DISPATCH_METHOD=y\n")
    cfg.firmware.flash_size = "4MB"
    ini = _generate_ini(cfg, project, "registerfi").read_text()
    line = next(line for line in ini.splitlines() if line.startswith("board_build.cmake_extra_args"))
    args = shlex.split(line.split(" = ", 1)[1])
    assert len(args) == 1
    assert args[0] == (f"-DSDKCONFIG_DEFAULTS={base.as_posix()};"
                       f"{(project / '.riftv/sdkconfig.runtime.registerfi').as_posix()}")
    runtime = (project / ".riftv/sdkconfig.runtime.registerfi").read_text()
    assert 'CONFIG_ESPTOOLPY_FLASHSIZE="4MB"' in runtime
    assert 'CONFIG_ESP_CONSOLE_UART_CUSTOM=y' in runtime
    assert f'CONFIG_ESP_CONSOLE_UART_BAUDRATE={cfg.firmware.monitor_speed}' in runtime


def test_new_conventional_pipeline_emits_an_importable_source(adaptive_fixture, tmp_path, monkeypatch):
    """Exercise prepare/build-archive/capture/classify/audit without pretending HIL."""
    import pandas as pd
    import yaml
    import riftv.experiment as module
    from riftv.adaptive_sfi import import_sfi, split_images
    cfg, _, raw = adaptive_fixture
    raw.pop("adaptive")
    src = tmp_path / "sfi_firmware" / "src"
    src.mkdir(parents=True)
    raw["firmware"]["src_dir"] = str(src)
    conventional = tmp_path / "conventional.yaml"
    conventional.write_text(yaml.safe_dump(raw), encoding="utf-8")
    sfi_cfg = load_config(conventional)
    exp = Experiment(sfi_cfg)
    exp.out_dir = tmp_path / "new_sfi"
    artifacts = exp.prepare()
    fault = pd.read_csv(artifacts.selected_csv).iloc[0].to_dict()
    # The fake capture below executes one synthetic fault, so declare that
    # one-fault fixture explicitly instead of claiming a complete sampled run.
    pd.DataFrame([fault]).to_csv(artifacts.selected_csv, index=False)
    source_manifest = exp.out_dir / "run_manifest.json"
    source_data = json.loads(source_manifest.read_text())
    source_data["selected_faults_sha256"] = sha256(artifacts.selected_csv)
    source_data["selected_faults_count"] = 1
    source_manifest.write_text(json.dumps(source_data))
    build = src.parent / ".pio/build/registerfi"
    build.mkdir(parents=True)
    (build / "firmware.bin").write_bytes(b"synthetic binary for archive test")
    exp._record_build()
    def capture(serial_cfg, jsonl, csv, **kwargs):
        rows = []
        for image, label in enumerate([1, 0, 1, 0]):
            rows.append(dict(event="result", phase="golden", mode="golden", fault_model="none", fault_id=-1,
                             image_id=image, label=label, pred_class=label, top1_prob=.99, status="ok"))
            rows.append(dict(event="result", phase="fault", mode="fault", fault_model="register",
                             fault_id=int(fault["fault_id"]), image_id=image, label=label,
                             pred_class=8 if label == 1 else 0, top1_prob=.95, status="ok",
                             injection_status="injected", operator_index=int(fault["op_index"]),
                             register_id=int(fault["register_id"]), bit_index=int(fault["bit_index"]),
                             time_slot_index=int(fault["time_slot_index"]), time_slot_count=int(fault["time_slot_count"])))
        pd.DataFrame(rows).to_csv(csv, index=False)
    monkeypatch.setattr(module, "uart_capture", capture)
    exp.run()
    exp.analyze()
    cfg.adaptive.initial_sfi_csv = str(exp.out_dir / "classified_results.csv")
    pool = import_sfi(cfg, tmp_path / "audit_new", split_images(cfg))
    assert len(pool) == 1
    manifest = json.loads((tmp_path / "audit_new/sfi_source_manifest.json").read_text())
    assert manifest["search_ready"]
    assert manifest["source_manifest"]["firmware_sha256"] == sha256(exp.out_dir / "firmware.bin")
    (build / "firmware.bin").write_bytes(b"different synthetic build")
    with pytest.raises(ValueError, match="new output directory"):
        exp._record_build()
    assert manifest["source_manifest"]["firmware_sha256"] == sha256(exp.out_dir / "firmware.bin")
