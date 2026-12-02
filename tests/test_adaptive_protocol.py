import json

import pytest

from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.adaptive_search import RegisterFault
from riftv.config import SerialConfig


class FirmwareMock:
    """Protocol-only double: no physical fault-injection claims."""
    def __init__(self):
        self.buffer = bytearray()
        self.commands = []
        self.boot = 1
        self.hash = "a" * 64
        self.group = None
        self.reset_on_run = False
        self.timeout_on_run = False
        self.stale = False
        self.mask = 3

    def emit(self, event):
        self.buffer.extend((json.dumps({"boot_id": self.boot, "firmware_hash": self.hash, **event}) + "\n").encode())

    def write(self, data):
        cmd = json.loads(data)
        self.commands.append(cmd)
        c, seq = cmd["cmd"], cmd["seq"]
        if c == "capabilities":
            self.emit(dict(event="capabilities", seq=seq, protocol_version=1, dynamic_group=True, max_faults=2, image_count=2))
        elif c == "clear_group":
            self.group = None
            self.emit(dict(event="clear_ack", seq=seq))
        elif c == "run_golden":
            for i, label in enumerate([1, 0]):
                self.emit(dict(event="result", phase="golden", image_id=i, label=label, pred_class=label, status="ok"))
            self.emit(dict(event="golden_done"))
        elif c == "set_group":
            self.group = cmd["group_id"]
            self.expected_mask = (1 << len(cmd["faults"])) - 1
            self.emit(dict(event="group_ack", seq=seq, group_id=self.group, accepted=True))
        elif c == "run_dynamic":
            if self.reset_on_run:
                self.reset_on_run = False
                self.boot += 1
                self.group = None
                self.emit(dict(event="boot"))
                return
            if self.timeout_on_run:
                self.timeout_on_run = False
                return
            i = cmd["img"]
            result = dict(event="result", seq=seq, group_id=self.group, image_id=i, label=1 if i == 0 else 0,
                          golden_pred_class=1 if i == 0 else 0, pred_class=8 if i == 0 else 0,
                          status="ok", applied_mask=self.mask & self.expected_mask)
            if self.stale:
                self.emit({**result, "seq": seq - 1, "pred_class": 9})
            self.emit(result)
            self.emit(dict(event="job_ack", seq=seq, group_id=self.group, image_id=i))

    def read(self, n):
        part = bytes(self.buffer[:n])
        del self.buffer[:n]
        return part


def connect(mock, recovery=None):
    client = DynamicClient(mock, SerialConfig(job_timeout_max_s=.2), recovery=recovery)
    client.handshake()
    client.run_golden()
    return client


def group():
    return [RegisterFault(3, 0, 1, 16, bit) for bit in [6, 7]]


def test_two_groups_same_firmware_and_correlated_acks():
    mock = FirmwareMock()
    mock.stale = True
    client = connect(mock)
    first = client.run_image(group(), 0)
    second = client.run_image([RegisterFault(3, 0, 1, 16, 8)], 1)
    assert first["pred_class"] == 8
    assert first["applied_mask"] == 3
    assert first["firmware_hash"] == second["firmware_hash"]
    assert first["group_id"] != second["group_id"]
    assert len([c for c in mock.commands if c["cmd"] == "set_group"]) == 2


def test_reset_records_failure_restores_golden_and_replays_group():
    mock = FirmwareMock()
    client = connect(mock)
    mock.reset_on_run = True
    row = client.run_image(group(), 0)
    assert row["status"] == "crash" and row["applied_mask"] == 0
    assert row["recovery_method"] == "natural_boot"
    client.run_image(group(), 1)
    assert len([c for c in mock.commands if c["cmd"] == "run_golden"]) == 2
    assert len([c for c in mock.commands if c["cmd"] == "set_group"]) == 2


def test_timeout_is_failure_and_recovery_does_not_turn_it_into_success():
    mock = FirmwareMock()
    def recover(client):
        mock.boot += 1
        client.boot_id = mock.boot
        return "test_reset"
    client = connect(mock, recover)
    mock.timeout_on_run = True
    result = client.run_image(group(), 0)
    assert result["status"] == "timeout" and result["pred_class"] == -1
    assert not result["job_ack_seen"]


def test_malformed_oversized_input_and_incompatible_version():
    mock = FirmwareMock()
    client = connect(mock)
    mock.buffer.extend(b'{"event":\n' + b'x' * 1100 + b'\n')
    result = client.run_image(group(), 0)
    assert result["pred_class"] == 8
    mock.hash = "b" * 64
    with pytest.raises(ProtocolError, match="changed"):
        client.handshake()
