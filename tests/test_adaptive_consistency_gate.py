"""Recovered fault outcomes must not masquerade as protocol inconsistencies."""
import json

import pytest

from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.adaptive_storage import context_digest
from riftv.adaptive_workflow import (_diagnostic_completed, archive_failed_gate_context,
                                     run_workflow)
from test_adaptive_workflow import UnifiedMock, setup
from test_adaptive_methodology import MethodologyMock, methodology_fixture


class RebootingMock(UnifiedMock):
    all_static = False

    def write(self, data):
        command = json.loads(data)
        if command["cmd"] == "set_group":
            self.faults = command["faults"]
        if (command["cmd"] == "run_dynamic" and command.get("injection_path") == "static_single"
                and (self.all_static or self.faults[0]["bit"] == 6)):
            self.current = command
            self.commands.append(command)
            self.boot += 1
            self.group = None
            self.emit(dict(event="boot"))
            return
        super().write(data)


def test_recovered_crashes_allow_search_with_other_completed_pairs(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    setup(cfg, tmp_path)
    cfg.adaptive.workflow.diagnostic_faults = 2
    mock = RebootingMock(cfg)
    output = tmp_path / "recovered"
    run_workflow(cfg, output, DynamicClient(mock, cfg.serial))
    session = output / "audit/diagnostics/session_0001"
    gate = json.loads((session / "gate.json").read_text())
    assert gate["passed"] and gate["unavailable_trials"] == 4
    assert gate["completed_trials"] == 12
    assert len(gate["unavailable_cases"]) == 2
    assert not gate["within_path_variable_cases"]
    rows = [json.loads(s) for s in (session / "diagnostic_observations.jsonl").read_text().splitlines()]
    assert all(r["recovery_method"] == "natural_boot" for r in rows if r["status"] == "crash")
    assert (output / "audit/checkpoint.json").exists()


def test_all_unavailable_path_cannot_pass_without_completed_pairs(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    setup(cfg, tmp_path)
    mock = RebootingMock(cfg)
    mock.all_static = True
    output = tmp_path / "unavailable"
    with pytest.raises(ProtocolError, match="insufficient completed paired observations"):
        run_workflow(cfg, output, DynamicClient(mock, cfg.serial))
    assert not (output / "audit/checkpoint.json").exists()


def test_recovered_distributed_crashes_keep_complete_application_witnesses(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    methodology_fixture(cfg, source, tmp_path)

    class MixedRebootingMock(MethodologyMock):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.crashed_images = set()

        def write(self, data):
            command = json.loads(data)
            image = command.get("img")
            if (command["cmd"] == "run_dynamic" and getattr(self, "distributed", False)
                    and image in (0, 1) and image not in self.crashed_images):
                self.crashed_images.add(image)
                self.current = command
                self.commands.append(command)
                self.boot += 1
                self.group = None
                self.emit(dict(event="boot"))
                return
            super().write(data)

    output = tmp_path / "distributed"
    run_workflow(cfg, output, DynamicClient(MixedRebootingMock(cfg), cfg.serial))
    gate = json.loads((output / "audit/diagnostics/session_0001/gate.json").read_text())
    assert gate["passed"] and gate["distributed_unavailable_trials"] == 2
    assert gate["distributed_trials"] == 4


def recovered_row():
    return dict(status="crash", firmware_hash="same", dispatched=True, inferred=False,
                confirmed_crash=True, boot_seen=True, recovery_method="natural_boot")


@pytest.mark.parametrize("fields,reason", [
    ({"firmware_hash": "other"}, "firmware identity mismatch"),
    ({"dispatched": False}, "missing physical dispatch"),
    ({"inferred": True}, "missing physical dispatch"),
    ({"confirmed_crash": False}, "without reboot evidence"),
    ({"boot_seen": False}, "without reboot evidence"),
    ({"recovery_method": "none"}, "without verified recovery"),
    ({"recovery_failed": True}, "without verified recovery"),
    ({"status": "communication_error"}, "invalid response status"),
    ({"status": "ok", "result_seen": True, "job_ack_seen": False}, "missing result"),
    ({"status": "ok", "result_seen": True, "job_ack_seen": True, "applied_mask": 0}, "partial injection"),
])
def test_recovery_never_bypasses_invalid_evidence(fields, reason):
    with pytest.raises(ProtocolError, match=reason):
        _diagnostic_completed({**recovered_row(), **fields}, 1, "same")


@pytest.mark.parametrize("status", ["crash", "timeout", "invoke_failed"])
def test_unavailable_outcome_is_never_a_completed_prediction(status):
    row = {**recovered_row(), "status": status, "result_seen": status == "invoke_failed",
           "job_ack_seen": status == "invoke_failed", "applied_mask": 1}
    assert _diagnostic_completed(row, 1, "same") is False


def failed_context(tmp_path):
    current = dict(host_code_sha256={"adaptive_workflow.py": "new", "adaptive_protocol.py": "same"},
                   config={"seed": 42}, firmware_hash="same", split={"search": [0, 1]})
    previous = {**current, "host_code_sha256": {**current["host_code_sha256"], "adaptive_workflow.py": "old"}}
    previous["context"] = context_digest(previous)
    session = tmp_path / "diagnostics/session_0001"
    session.mkdir(parents=True)
    (session / "gate.json").write_text(json.dumps({"passed": False}))
    return current, previous, session


def test_failed_gate_host_update_archives_old_identity_and_uses_new_context(tmp_path):
    current, previous, _ = failed_context(tmp_path)
    record = archive_failed_gate_context(tmp_path, current, previous)
    assert json.loads((tmp_path / record["previous_manifest"]).read_text()) == previous
    assert record["previous_context"] == previous["context"] != context_digest(current)


@pytest.mark.parametrize("marker", ["checkpoint.json", "candidates.jsonl", "observations.jsonl",
                                    "selection_frozen.json", "evaluation_started.json"])
def test_existing_search_work_prevents_context_restart(tmp_path, marker):
    current, previous, _ = failed_context(tmp_path)
    (tmp_path / marker).write_text("{}")
    assert archive_failed_gate_context(tmp_path, current, previous) is None
    assert not list(tmp_path.glob("diagnostics/pre_search_manifest_*"))


@pytest.mark.parametrize("change", ["config", "firmware", "other_source", "passed", "unfinished"])
def test_context_restart_rejects_scientific_changes_and_unproven_gate_state(tmp_path, change):
    current, previous, session = failed_context(tmp_path)
    if change == "config":
        current["config"] = {"seed": 43}
    elif change == "firmware":
        current["firmware_hash"] = "different"
    elif change == "other_source":
        current["host_code_sha256"]["adaptive_protocol.py"] = "different"
    elif change == "passed":
        (session / "gate.json").write_text(json.dumps({"passed": True}))
    else:
        (session / "gate.json").unlink()
    assert archive_failed_gate_context(tmp_path, current, previous) is None


def test_resume_after_gate_patch_rechecks_before_search(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    mock = setup(cfg, tmp_path)
    mock.partial = True
    output = tmp_path / "resume"
    with pytest.raises(ProtocolError, match="partial injection"):
        run_workflow(cfg, output, DynamicClient(mock, cfg.serial))
    path = output / "audit/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["host_code_sha256"]["adaptive_workflow.py"] = "previous gate source"
    identity = {key: manifest[key] for key in (
        "experiment_protocol", "yaml_sha256", "config", "split", "validation_dataset", "firmware_hash",
        "capabilities", "source", "model_sha256", "campaign", "configured_firmware", "host_code_sha256", "golden_identity")}
    manifest["context"] = context_digest(identity)
    path.write_text(json.dumps(manifest))
    mock.partial = False
    run_workflow(cfg, output, DynamicClient(mock, cfg.serial))
    updated = json.loads(path.read_text())
    archive = output / "audit" / updated["pre_search_restart"]["previous_manifest"]
    assert json.loads(archive.read_text()) == manifest
    assert updated["context"] != manifest["context"]
    assert json.loads((output / "audit/diagnostics/session_0002/gate.json").read_text())["passed"]
