"""Host-only regression coverage for balanced SFI crash inference and resume."""
import json
import queue

import pandas as pd
import pytest

from riftv.config import SerialConfig
from riftv.sfi_storage import SfiLedger
from riftv.uart import capture, build_csv


IDENTITY = {"firmware_file_elf_sha256": "a" * 64}


class SerialMock:
    def __init__(self, images=5, crash_images=None):
        self.images = images
        self.crash_images = set(range(images)) if crash_images is None else set(crash_images)
        self.queue, self.commands = queue.Queue(), []
        self.emit(dict(event="boot", firmware_hash=IDENTITY["firmware_file_elf_sha256"]))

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
            for image in range(self.images):
                self.emit(dict(event="result", phase="golden", fault_id=-1,
                               image_id=image, pred_class=image, label=image, status="ok"))
            self.emit(dict(event="golden_done"))
        elif cmd["cmd"] == "run_job":
            if cmd["fi"] == 0 and cmd["img"] in self.crash_images:
                self.emit(dict(event="boot", firmware_hash=IDENTITY["firmware_file_elf_sha256"]))
            else:
                self.emit(dict(event="result", phase="fault", mode="fault", fault_model="register",
                               fault_id=[10, 20][cmd["fi"]], image_id=cmd["img"], pred_class=1,
                               status="ok", injection_status="injected"))
                self.emit(dict(event="job_ack"))
        elif cmd["cmd"] == "done":
            self.emit(dict(event="done"))

    def flush(self):
        pass

    def close(self):
        pass


def run_capture(tmp_path, monkeypatch, threshold, *, stop_after=None, crash_images=None):
    pd.DataFrame({"fault_id": [10, 20]}).to_csv(tmp_path / "selected_register_faults.csv", index=False)
    ledger = SfiLedger(tmp_path, IDENTITY, [10, 20], 5, crash_inference_threshold=threshold)
    serial = SerialMock(crash_images=crash_images)
    monkeypatch.setattr("riftv.uart._open_port_after_reset", lambda *args: serial)
    capture(SerialConfig(port="mock", crash_inference_threshold=threshold, job_timeout_max_s=.1),
            tmp_path / "results.jsonl", tmp_path / "results.csv", fault_count=2,
            image_count=5, campaign_type="register", ledger=ledger, stop_after=stop_after)
    jobs = [cmd for cmd in serial.commands if cmd["cmd"] == "run_job"]
    return ledger, jobs


@pytest.mark.parametrize("threshold,physical,inferred", [(0, 10, 0), (1, 6, 4), (2, 7, 3)])
def test_balanced_uart_inference_counts_csv_and_resume(tmp_path, monkeypatch, threshold, physical, inferred):
    ledger, jobs = run_capture(tmp_path, monkeypatch, threshold)
    assert len(jobs) == physical
    assert len(ledger.done) == physical and len(ledger.inferred) == inferred
    assert not ledger.pending()
    checkpoint = json.loads(ledger.checkpoint.read_text())
    assert checkpoint["physically_observed_pairs"] == physical
    assert checkpoint["observed_crashes"] == (5 if threshold == 0 else threshold)
    assert checkpoint["inferred_pairs"] == inferred and checkpoint["completed_pairs"] == 10
    assert checkpoint["pending_pairs"] == 0
    before = pd.read_csv(tmp_path / "results.csv")
    faults = before[before.phase == "fault"]
    assert len(faults) == 10 and faults.inferred.eq(True).sum() == inferred
    if inferred:
        skipped = faults[faults.inferred.eq(True)]
        assert skipped.status.eq("crash").all() and skipped.elapsed_ms.isna().all()
        assert skipped.result_seen.eq(False).all() and skipped.job_ack_seen.eq(False).all()
    build_csv(ledger.path, tmp_path / "rebuilt.csv", campaign_type="register")
    pd.testing.assert_frame_equal(before, pd.read_csv(tmp_path / "rebuilt.csv"))
    resumed = SfiLedger(tmp_path, IDENTITY, [10, 20], 5, crash_inference_threshold=threshold)
    assert resumed.done == ledger.done and resumed.inferred == ledger.inferred and not resumed.pending()


@pytest.mark.parametrize("stop_after", [6, 8])
def test_resume_after_parent_crash_or_partial_inference(tmp_path, monkeypatch, stop_after):
    ledger, jobs = run_capture(tmp_path, monkeypatch, 1, stop_after=stop_after)
    assert jobs == [{"cmd": "run_job", "fi": 0, "img": 0}]
    assert len(ledger.inferred) == stop_after - 6
    resumed, jobs = run_capture(tmp_path, monkeypatch, 1)
    assert len(jobs) == 5 and all(cmd["fi"] == 1 for cmd in jobs)
    assert len(resumed.done) == 6 and len(resumed.inferred) == 4 and not resumed.pending()


def test_resume_restores_streak_and_success_resets_it(tmp_path, monkeypatch):
    crashes = [0, 2, 3, 4]
    ledger, jobs = run_capture(tmp_path, monkeypatch, 2, stop_after=8, crash_images=crashes)
    assert len(jobs) == 3 and ledger.crash_streaks == {10: 1} and not ledger.inferred
    resumed, jobs = run_capture(tmp_path, monkeypatch, 2, crash_images=crashes)
    assert jobs[0] == {"cmd": "run_job", "fi": 0, "img": 3}
    assert all(cmd["fi"] != 0 or cmd["img"] == 3 for cmd in jobs)
    assert resumed.inferred == {(10, 4)} and not resumed.pending()


def test_inference_policy_frozen_and_failed_write_does_not_complete_pairs(tmp_path, monkeypatch):
    ledger = SfiLedger(tmp_path, IDENTITY, [10], 3, crash_inference_threshold=1)
    row = dict(event="result", phase="fault", fault_id=10, image_id=0, status="crash")
    with pytest.raises(ValueError, match="physical crash evidence"):
        ledger.append({**row, "inferred": True})

    def fail_sync(fd):
        raise OSError("simulated disk error")

    with monkeypatch.context() as patch:
        patch.setattr("riftv.sfi_storage.os.fsync", fail_sync)
        with pytest.raises(OSError):
            ledger.append(row)
    assert not ledger.done and not ledger.inferred and not ledger.crash_streaks and not ledger.inference_meta
    # Complete uncheckpointed records are recovered from the durable log.
    resumed = SfiLedger(tmp_path, IDENTITY, [10], 3, crash_inference_threshold=1)
    assert resumed.done == {(10, 0)} and resumed.crash_streaks == {10: 1}
    resumed.append({**row, "image_id": 1, "inferred": True})
    with monkeypatch.context() as patch:
        patch.setattr("riftv.sfi_storage.os.fsync", fail_sync)
        with pytest.raises(OSError):
            resumed.append({**row, "image_id": 2, "inferred": True})
    assert resumed.inferred == {(10, 1)} and resumed.crash_streaks == {10: 1}
    with pytest.raises(ValueError, match="threshold changed"):
        SfiLedger(tmp_path, IDENTITY, [10], 3, crash_inference_threshold=0)


def test_experiment_run_accepts_balanced_inference(adaptive_fixture, tmp_path, monkeypatch):
    from riftv.experiment import Experiment

    cfg, _, _ = adaptive_fixture
    cfg.adaptive.enabled = False
    cfg.balanced_dataset.enabled = True
    cfg.serial.crash_inference_threshold = 1
    exp = Experiment(cfg)
    exp.out_dir = tmp_path / "run"
    exp.out_dir.mkdir()
    pd.DataFrame({"fault_id": [10, 20]}).to_csv(exp.out_dir / "selected_register_faults.csv", index=False)
    monkeypatch.setattr("riftv.sfi_storage.sfi_identity", lambda *args: IDENTITY)
    monkeypatch.setattr("riftv.balanced_dataset.verify_balanced", lambda cfg: None)
    captured = []
    monkeypatch.setattr("riftv.experiment.uart_capture", lambda *args, **kwargs: captured.append(kwargs))
    exp.run()
    assert captured[0]["ledger"].crash_inference_threshold == 1
    assert captured[0]["fault_count"] == 2 and captured[0]["image_count"] == 4
    ledger = captured[0]["ledger"]
    for image in range(4):
        ledger.append(dict(event="result", phase="golden", image_id=image, pred_class=image))
    for fid in (10, 20):
        for image in range(4):
            ledger.append(dict(event="result", phase="fault", mode="fault", fault_model="register",
                               fault_id=fid, image_id=image, status="crash", injection_status="crash",
                               pred_class=-1, inferred=image > 0))
    ledger.save()
    manifest = exp.out_dir / "run_manifest.json"
    manifest.write_text(json.dumps({"fixture": "retained"}), encoding="utf-8")
    captured.clear()
    csv = exp.run()
    assert not captured  # A finished campaign must rebuild without opening UART.
    from riftv.adaptive_sfi import sha256
    assert json.loads(manifest.read_text()) == {"fixture": "retained", "results_sha256": sha256(csv)}
