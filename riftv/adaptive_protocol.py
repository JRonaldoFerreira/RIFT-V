"""Bounded JSONL client with correlation, per-member evidence and reset recovery."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Callable

from riftv.adaptive_search import canonical_group, group_id
from riftv.config import SerialConfig, MAX_DYNAMIC_FAULTS

PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 4096


class ProtocolError(RuntimeError):
    pass


class DeviceReset(ProtocolError):
    pass


class DynamicClient:
    """A supplied serial-like stream/recovery callback also supports hardware-free tests."""

    def __init__(self, stream, serial_cfg: SerialConfig, log: Callable | None = None,
                 recovery: Callable | None = None, progress: Callable | None = None):
        self.stream, self.cfg = stream, serial_cfg
        self.log = log or (lambda event: None)
        self.recovery = recovery
        self.progress = progress
        self.seq = 0
        self.boot_id = None
        self.firmware_hash = None
        self.active_group = None
        self.golden = {}
        self.buffer = bytearray()
        self.discarding = False
        self.capabilities = {}
        self.golden_reference = None
        self.required_max_faults = 1

    def _notify(self, event, **fields):
        if self.progress is not None:
            self.progress({"event": event, **fields})

    def _send(self, cmd, **fields):
        if self.seq >= 2147483647:
            raise ProtocolError("Protocol sequence exhausted; start a new session.")
        self.seq += 1
        payload = {"cmd": cmd, "seq": self.seq, **fields}
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
        if len(data) > min(MAX_LINE_BYTES, self.capabilities.get("max_line_bytes", 1024)):
            raise ProtocolError("Command exceeds firmware line limit.")
        self.stream.write(data)
        self.log({"direction": "tx", **payload})
        return self.seq

    def _read(self, deadline):
        while time.monotonic() < deadline:
            part = self.stream.read(1)
            if not part:
                self._notify("heartbeat")
                continue
            if part != b"\n":
                if len(self.buffer) >= MAX_LINE_BYTES:
                    self.buffer.clear()
                    self.discarding = True
                elif not self.discarding:
                    self.buffer.extend(part)
                continue
            raw = bytes(self.buffer)
            self.buffer.clear()
            if self.discarding:
                self.discarding = False
                self.log({"direction": "rx", "event": "malformed", "reason": "oversized_line"})
                continue
            try:
                event = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                self.log({"direction": "rx", "event": "malformed", "reason": "invalid_json"})
                continue
            if not isinstance(event, dict):
                continue
            self.log({"direction": "rx", **event})
            if event.get("event") == "boot" and event.get("boot_id") is not None:
                boot = event["boot_id"]
                old = self.boot_id
                self.boot_id = boot
                if old is not None and old != boot:
                    self.active_group = None
                    self.golden = {}
                    raise DeviceReset("Device rebooted; active group and golden invalidated.")
            return event
        raise TimeoutError("Timed out waiting for a firmware event.")

    def _wait(self, name, seq, timeout=None, **identity):
        deadline = time.monotonic() + (timeout if timeout is not None else self.cfg.job_timeout_max_s)
        while True:
            event = self._read(deadline)
            if event.get("event") == "error" and event.get("seq") in (None, -1, seq):
                raise ProtocolError(event.get("msg", "firmware rejected command"))
            if event.get("seq") != seq:
                continue
            if event.get("event") != name or any(event.get(k) != v for k, v in identity.items()):
                continue
            if name != "capabilities":
                if event.get("boot_id") != self.boot_id or event.get("firmware_hash") != self.firmware_hash:
                    raise ProtocolError("Reply identity disagrees with negotiated firmware/boot.")
            return event

    def handshake(self):
        seq = self._send("capabilities")
        event = self._wait("capabilities", seq, self.cfg.boot_timeout_s)
        firmware_hash = event.get("firmware_hash", "")
        if (event.get("protocol_version") != PROTOCOL_VERSION or not event.get("dynamic_group")
                or type(event.get("max_faults")) is not int
                or not self.required_max_faults <= event["max_faults"] <= MAX_DYNAMIC_FAULTS
                or not event.get("boot_id")
                or not isinstance(firmware_hash, str) or len(firmware_hash) != 64
                or any(c not in "0123456789abcdef" for c in firmware_hash)):
            raise ProtocolError("Incompatible firmware; build/flash adaptive mode first.")
        if self.firmware_hash and self.firmware_hash != firmware_hash:
            raise ProtocolError("Firmware hash changed during the adaptive session.")
        self.firmware_hash, self.boot_id = firmware_hash, event["boot_id"]
        self.capabilities = event
        self.active_group = None
        return event

    def run_golden(self):
        # Legacy golden messages are deliberately supported, but never used as
        # evidence for a dynamic fault. Re-run profiling after every reset.
        self._notify("golden_started", total=self.capabilities.get("image_count", 0))
        self.clear_group()
        self._send("run_golden")
        result = {}
        deadline = time.monotonic() + max(self.cfg.boot_timeout_s, self.cfg.job_timeout_max_s)
        while True:
            event = self._read(deadline)
            if event.get("event") == "result" and event.get("phase") == "golden":
                if event.get("status") != "ok":
                    raise ProtocolError("Golden inference failed.")
                image = event.get("image_id")
                if image in result:
                    raise ProtocolError("Duplicate golden image.")
                result[image] = event
                self._notify("golden_image_completed", completed=len(result),
                             total=self.capabilities.get("image_count", 0))
            if event.get("event") == "golden_done":
                break
        if not result or len(result) != self.capabilities.get("image_count"):
            raise ProtocolError("Incomplete golden phase; no adaptive evaluations dispatched.")
        reference = {i: (r["label"], r["pred_class"]) for i, r in result.items()}
        if self.golden_reference is not None and self.golden_reference != reference:
            raise ProtocolError("Golden prediction/label changed after recovery; stop this experiment.")
        self.golden_reference = reference
        self.golden = result
        self._notify("golden_completed", total=len(result))
        return result

    def set_group(self, faults):
        group = canonical_group(faults)
        if len(group) > self.capabilities.get("max_faults", 0):
            raise ProtocolError("Group exceeds the negotiated firmware capacity.")
        self.active_group = None
        gid = group_id(group)
        seq = self._send("set_group", group_id=gid, faults=[asdict(f) for f in group])
        ack = self._wait("group_ack", seq, group_id=gid)
        if ack.get("accepted") is not True:
            raise ProtocolError("Dynamic group rejected.")
        self.active_group = (gid, group)

    def clear_group(self):
        self.active_group = None
        self._wait("clear_ack", self._send("clear_group"))

    def _recover(self, already_booted=False):
        self.active_group = None
        self.golden = {}
        self.buffer.clear()
        self.discarding = False
        method = "natural_boot"
        if not already_booted:
            if self.recovery is None:
                raise ProtocolError("Device recovery is unavailable; observation recorded, session stopped.")
            method = self.recovery(self)
            if not method:
                raise ProtocolError("Device could not recover; session stopped.")
        self.handshake()
        self.run_golden()
        return method

    def run_image(self, faults, image: int):
        group = canonical_group(faults)
        gid = group_id(group)
        golden = dict(self.golden.get(image, {}))
        if not golden:
            raise ProtocolError("Image has no audited golden reference.")
        start = time.monotonic()
        seq = None
        try:
            if self.active_group != (gid, group):
                self.set_group(group)
            seq = self._send("run_dynamic", group_id=gid, img=image)
            result = self._wait("result", seq, group_id=gid, image_id=image)
            ack = self._wait("job_ack", seq, group_id=gid, image_id=image)
            mask = result.get("applied_mask")
            if type(mask) is not int or not 0 <= mask < (1 << len(group)):
                raise ProtocolError("Invalid per-member application evidence.")
            if (result.get("fault_count", len(group)) != len(group)
                    or result.get("applied_count", mask.bit_count()) != mask.bit_count()):
                raise ProtocolError("Inconsistent per-member application counts.")
            if result.get("golden_pred_class") != golden["pred_class"] or result.get("label") != golden["label"]:
                raise ProtocolError("Dynamic result disagrees with the golden reference.")
            return {**result, "dispatched": True, "result_seen": True, "job_ack_seen": bool(ack),
                    "inferred": False, "recovery_method": "none", "elapsed_ms": (time.monotonic() - start) * 1000,
                    "timeout_ms": self.cfg.job_timeout_max_s * 1000}
        except (DeviceReset, TimeoutError, OSError) as exc:
            row = {"event": "result", "group_id": gid, "image_id": image, "seq": seq,
                   "boot_id": self.boot_id, "firmware_hash": self.firmware_hash,
                   "label": golden["label"], "golden_pred_class": golden["pred_class"],
                   "pred_class": -1, "status": "crash" if isinstance(exc, DeviceReset) else "timeout",
                   "applied_mask": 0, "dispatched": seq is not None, "inferred": False,
                   "result_seen": False, "job_ack_seen": False, "boot_seen": isinstance(exc, DeviceReset),
                   "elapsed_ms": (time.monotonic() - start) * 1000,
                   "timeout_ms": self.cfg.job_timeout_max_s * 1000}
            # Record a failed attempt BEFORE recovery, even if recovery fails.
            self.log({"direction": "audit", **row})
            self._notify("recovery_started", image=image, reason=f"{row['status']}: {exc}")
            try:
                row["recovery_method"] = self._recover(isinstance(exc, DeviceReset))
            except ProtocolError as recovery_error:
                row["status"] = "fatal_hang"
                self.log({"direction": "audit", **row, "recovery_failed": True})
                self._notify("recovery_failed", reason=str(recovery_error))
                raise
            self._notify("recovery_completed", method=row["recovery_method"])
            return row
