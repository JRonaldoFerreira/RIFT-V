"""Exercise production recovery with cached predictions and measured timings."""
import json

import pandas as pd
import pytest

from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.config import SerialConfig
from riftv.golden_cache import GoldenSnapshot
from riftv.sfi_storage import SfiLedger
from riftv.uart import capture
from test_adaptive_protocol import FirmwareMock, group
from test_sfi_crash_inference import SerialMock, IDENTITY


PROFILES = {3: dict(operator_index=3, mean_duration_us=1837, samples=400)}


class CachedSerial(SerialMock):
    def __init__(self, supported=True, reject=False, ack_change=None, profiles=True, periodic_ready=False):
        self.boot = 0
        self.supported, self.reject, self.ack_change = supported, reject, ack_change or {}
        self.send_profiles = profiles
        self.periodic_ready = periodic_ready
        self.measured_profiles = None
        super().__init__()

    def emit(self, row):
        if row.get("event") == "boot":
            self.boot += 1
            self.measured_profiles = None
            row = {**row, "boot_id": self.boot}
            if self.supported:
                row["golden_restore"] = 1
        super().emit(row)

    def write(self, data):
        cmd = json.loads(data)
        if cmd["cmd"] == "run_golden":
            self.commands.append(cmd)
            self.measured_profiles = [[3, 1837, 400]]
            for image in range(self.images):
                self.emit(dict(event="result", phase="golden", fault_id=-1, image_id=image,
                               label=image, pred_class=image, top1_prob=.9, status="ok"))
            if self.send_profiles:
                for row in PROFILES.values():
                    self.emit(dict(event="op_profile", **row))
            if self.periodic_ready:
                super().emit(dict(event="boot", boot_id=self.boot,
                                  firmware_hash=IDENTITY["firmware_file_elf_sha256"], golden_restore=1))
            self.emit(dict(event="golden_done"))
        elif cmd["cmd"] == "restore_golden":
            self.commands.append(cmd)
            if self.reject:
                self.emit(dict(event="error", seq=-1, msg="invalid_golden_cache"))
                return
            assert cmd["firmware_hash"] == IDENTITY["firmware_file_elf_sha256"]
            assert cmd["predictions_hex"] == "00000001000200030004"
            self.measured_profiles = cmd["profiles"]
            # A stale sequence and an idle announcement cannot unlock jobs.
            super().emit(dict(event="boot", boot_id=self.boot,
                              firmware_hash=cmd["firmware_hash"], golden_restore=1))
            ack = dict(event="golden_restored", seq=cmd["seq"], boot_id=self.boot,
                       firmware_hash=cmd["firmware_hash"], image_start=0, image_count=5,
                       profile_count=len(cmd["profiles"]), warmup_images=1, warmup_image=0, warmup_pred_class=0)
            super().emit({**ack, "seq": cmd["seq"] - 1})
            self.emit({**ack, **self.ack_change})
        else:
            if cmd["cmd"] == "run_job":
                assert self.measured_profiles == [[3, 1837, 400]], "Lost or changed injection timing"
                if self.periodic_ready:
                    super().emit(dict(event="boot", boot_id=self.boot,
                                      firmware_hash=IDENTITY["firmware_file_elf_sha256"], golden_restore=1))
            super().write(data)


def capture_cached(tmp_path, monkeypatch, serial):
    pd.DataFrame({"fault_id": [10, 20]}).to_csv(tmp_path / "selected_register_faults.csv", index=False)
    monkeypatch.setattr("riftv.uart._open_port_after_reset", lambda *args: serial)
    ledger = SfiLedger(tmp_path, IDENTITY, [10, 20], 5, crash_inference_threshold=1)
    capture(SerialConfig(port="mock", crash_inference_threshold=1, job_timeout_max_s=.1),
            tmp_path / "results.jsonl", tmp_path / "results.csv", fault_count=2, image_count=5,
            campaign_type="register", ledger=ledger)
    return ledger


@pytest.mark.parametrize("supported,reject,profiles,golden_runs,restores", [
    (True, False, True, 1, 1), (False, False, True, 2, 0),
    (True, True, True, 2, 1), (True, False, False, 2, 0),
])
def test_sfi_reuses_measured_profiles_or_falls_back(tmp_path, monkeypatch, supported, reject, profiles,
                                                  golden_runs, restores):
    serial = CachedSerial(supported=supported, reject=reject, profiles=profiles)
    ledger = capture_cached(tmp_path, monkeypatch, serial)
    assert len([c for c in serial.commands if c["cmd"] == "run_golden"]) == golden_runs
    assert len([c for c in serial.commands if c["cmd"] == "restore_golden"]) == restores
    assert len(ledger.done) == 6 and len(ledger.inferred) == 4 and not ledger.pending()
    results = pd.read_csv(tmp_path / "results.csv")
    successes = results[(results.phase == "fault") & (results.status == "ok")]
    assert (successes.golden_pred_class == successes.image_id).all()
    assert successes.golden_top1_prob.eq(.9).all()
    log = [json.loads(line) for line in ledger.path.read_text().splitlines()]
    assert len([r for r in log if r.get("phase") == "golden"]) == 5
    assert sum(r.get("event") == "_golden_restored" for r in log) == int(supported and profiles and not reject)


@pytest.mark.parametrize("change", [{"boot_id": 999}, {"firmware_hash": "b" * 64},
                                    {"image_count": 4}, {"profile_count": 0},
                                    {"warmup_images": 0}, {"warmup_pred_class": 9}])
def test_sfi_bad_restore_ack_never_dispatches_next_fault(tmp_path, monkeypatch, change):
    serial = CachedSerial(ack_change=change)
    with pytest.raises(ValueError, match="acknowledgement"):
        capture_cached(tmp_path, monkeypatch, serial)
    assert [c for c in serial.commands if c["cmd"] == "run_job"] == [{"cmd": "run_job", "fi": 0, "img": 0}]


def test_sfi_same_boot_ready_does_not_restart_golden_or_infer_false_crashes(tmp_path, monkeypatch):
    serial = CachedSerial(periodic_ready=True)
    ledger = capture_cached(tmp_path, monkeypatch, serial)
    assert len([c for c in serial.commands if c["cmd"] == "run_golden"]) == 1
    assert len([c for c in serial.commands if c["cmd"] == "run_job"]) == 6
    assert ledger.crashes == 1 and len(ledger.inferred) == 4 and not ledger.pending()


class CachedDynamic(FirmwareMock):
    def __init__(self, reject=False, ack_change=None):
        super().__init__()
        self.reject, self.ack_change = reject, ack_change or {}
        self.total_images = 6

    def write(self, data):
        cmd = json.loads(data)
        if cmd["cmd"] == "capabilities":
            self.commands.append(cmd)
            self.emit(dict(event="capabilities", seq=cmd["seq"], protocol_version=1, dynamic_group=True,
                           max_faults=2, image_count=self.total_images, golden_restore=1,
                           scoped_golden=True, max_line_bytes=4096))
        elif cmd["cmd"] == "run_golden":
            self.commands.append(cmd)
            start, count = cmd.get("image_start", 0), cmd.get("image_count", self.total_images)
            for i in range(start, start + count):
                label = int(i == 0)
                self.emit(dict(event="result", phase="golden", image_id=i, label=label,
                               pred_class=label, status="ok"))
            self.emit(dict(event="op_profile", **PROFILES[3]))
            self.emit(dict(event="golden_done"))
        elif cmd["cmd"] == "restore_golden":
            self.commands.append(cmd)
            if self.reject:
                self.emit(dict(event="error", seq=cmd["seq"], msg="invalid_golden_cache"))
            else:
                assert cmd["profiles"] == [[3, 1837, 400]]
                self.emit(dict(event="golden_restored", seq=cmd["seq"], image_start=cmd["image_start"],
                               image_count=cmd["image_count"], profile_count=1, warmup_images=1,
                               warmup_image=cmd["image_start"], warmup_pred_class=int(cmd["image_start"] == 0),
                               **self.ack_change))
        else:
            super().write(data)


@pytest.mark.parametrize("scope", [None, (4, 6)])
@pytest.mark.parametrize("reject", [False, True])
def test_adaptive_recovery_restores_only_the_measured_scope(scope, reject):
    mock = CachedDynamic(reject=reject)
    events = []
    client = DynamicClient(mock, SerialConfig(job_timeout_max_s=.1), log=events.append)
    client.handshake()
    client.golden_image_range = scope
    golden = client.run_golden()
    mock.reset_on_run = True
    image = 0 if scope is None else 4
    failed = client.run_image(group(), image)
    assert failed["status"] == "crash" and failed["confirmed_crash"]
    assert {i: (r["label"], r["pred_class"]) for i, r in client.golden.items()} == {
        i: (r["label"], r["pred_class"]) for i, r in golden.items()}
    if not reject:
        assert client.golden == golden  # Reused measurements retain their original boot provenance.
    next_row = client.run_image(group(), image + 1)
    assert next_row["status"] == "ok" and not next_row["inferred"]
    assert len([c for c in mock.commands if c["cmd"] == "run_golden"]) == (2 if reject else 1)
    restored = [c for c in mock.commands if c["cmd"] == "restore_golden"]
    assert len(restored) == 1
    assert (restored[0]["image_start"], restored[0]["image_count"]) == ((0, 6) if scope is None else (4, 2))
    assert any(e.get("event") == "golden_restored" for e in events) != reject


def test_adaptive_bad_boot_ack_preserves_crash_and_stops_recovery():
    mock = CachedDynamic(ack_change={"boot_id": 999})
    client = DynamicClient(mock, SerialConfig(job_timeout_max_s=.1))
    client.handshake()
    client.run_golden()
    mock.reset_on_run = True
    with pytest.raises(ProtocolError, match="Recovery failed") as caught:
        client.run_image(group(), 0)
    assert caught.value.observation["confirmed_crash"]
    assert len([c for c in mock.commands if c["cmd"] == "run_dynamic"]) == 1


def test_full_600_image_cache_fits_protocol_and_requires_valid_measurements():
    golden = {i: dict(pred_class=i % 10, status="ok") for i in range(600)}
    profiles = {i: dict(mean_duration_us=2147483647, samples=2147483647) for i in range(32)}
    snapshot = GoldenSnapshot(golden, profiles, "a" * 64, 0, 600)
    command = {"cmd": "restore_golden", "seq": 2147483647, **snapshot.fields}
    assert len(json.dumps(command, separators=(",", ":")).encode()) + 1 <= 4096
    with pytest.raises(ValueError, match="complete"):
        GoldenSnapshot({0: golden[0]}, profiles, "a" * 64, 0, 600)
    with pytest.raises(ValueError, match="profiles"):
        GoldenSnapshot(golden, {}, "a" * 64, 0, 600)
