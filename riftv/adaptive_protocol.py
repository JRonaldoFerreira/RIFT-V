"""Bounded JSONL client with correlation, per-member evidence and reset recovery."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from collections import deque
from typing import Callable

from riftv.adaptive_search import canonical_group, group_id
from riftv.config import SerialConfig, MAX_DYNAMIC_FAULTS
from riftv.golden_cache import GoldenSnapshot
from riftv.output_metrics import validate_output, output_delta

PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 4096


class ProtocolError(RuntimeError):
    pass


class DeviceReset(ProtocolError):
    pass


class CommunicationError(ProtocolError):
    """Transport failure is not evidence of a fault-induced device crash."""


class IncompleteGolden(ProtocolError):
    def __init__(self, received, expected, missing):
        self.received, self.expected, self.missing = received, expected, missing
        super().__init__(f"Incomplete golden phase: received {received}/{expected}; "
                         f"missing image IDs={missing}; no adaptive evaluations dispatched.")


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
        self.pending_bytes = deque()
        self.discarding = False
        self.capabilities = {}
        self.golden_reference = None
        self.required_max_faults = 1
        self.golden_image_range = None  # [start, stop); retained across recovery
        self.golden_snapshot = None
        self.operator_profiles = {}
        self.output_vector_enabled = False
        self.combination_domain = "intra_operator"

    def _notify(self, event, **fields):
        if event.startswith(("recovery_", "golden_")) and event != "golden_image_completed":
            self.log({"direction": "telemetry", "event": event, **fields})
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
            if not self.pending_bytes:
                # Drain queued serial bytes in bounded chunks, avoiding a
                # Windows driver call for every byte of a 300-image golden.
                size = max(1, min(getattr(self.stream, "in_waiting", 0), MAX_LINE_BYTES))
                try:
                    part = self.stream.read(size)
                except TimeoutError as exc:
                    self._notify("serial_timeout", detail=str(exc))
                    raise
                if not part:
                    self._notify("heartbeat")
                    continue
                self.pending_bytes.extend(part)
            byte = self.pending_bytes.popleft()
            if byte != 10:
                if len(self.buffer) >= MAX_LINE_BYTES:
                    self.buffer.clear()
                    self.discarding = True
                elif not self.discarding:
                    self.buffer.append(byte)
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
            if "output_int8" in event:
                event["output_wire_bytes"] = len(raw) + 1
            if event.get("event") == "boot" and event.get("boot_id") is not None:
                boot = event["boot_id"]
                old = self.boot_id
                self.boot_id = boot
                if old is not None and old != boot:
                    self.active_group = None
                    self.golden = {}
                    error = DeviceReset("Device rebooted; active group and golden invalidated.")
                    error.boot_event = event
                    raise error
            return event
        self._notify("serial_timeout", detail="Timed out waiting for a firmware event")
        raise TimeoutError("Timed out waiting for a firmware event.")

    def _wait(self, name, seq, timeout=None, **identity):
        self._notify("serial_wait", detail=f"Waiting for firmware response: {name} seq={seq}")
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
        self._notify("hardware_status", detail="Initializing handshake; waiting for capabilities response")
        seq = self._send("capabilities")
        event = self._wait("capabilities", seq, self.cfg.boot_timeout_s)
        self._notify("hardware_status", detail="Handshake response received; checking firmware identity")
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
        self._notify("hardware_status", detail="Connected successfully; handshake identity verified")
        self.active_group = None
        if self.output_vector_enabled:
            self.configure_diagnostics(True)
        return event

    def configure_diagnostics(self, output_vector=False):
        if type(output_vector) is not bool or self.capabilities.get("output_vector") != 1:
            raise ProtocolError("Optional output diagnostics require compatible firmware.")
        seq = self._send("set_diagnostics", output_vector=output_vector)
        ack = self._wait("diagnostics_ack", seq)
        if ack.get("output_vector") is not output_vector:
            raise ProtocolError("Output diagnostics were not acknowledged.")
        self.output_vector_enabled = output_vector

    def run_golden(self):
        # Retry only at an observed golden_done boundary. Never combine
        # partial passes or retry an in-flight, timed-out uncorrelated pass.
        self.golden = {}
        self.golden_snapshot = None
        observed = {}
        attempts = self.cfg.adaptive_golden_max_attempts
        for attempt in range(1, attempts + 1):
            try:
                return self._golden_pass(observed, attempt, attempts)
            except IncompleteGolden as exc:
                self._notify("golden_incomplete", received=exc.received, total=exc.expected,
                             missing_image_ids=exc.missing, attempt=attempt, max_attempts=attempts)
                if attempt == attempts:
                    raise
                self._notify("golden_retry", attempt=attempt + 1, max_attempts=attempts,
                             reason=str(exc))

    def _golden_pass(self, observed, attempt, attempts):
        # Legacy golden messages are deliberately supported, but never used as
        # evidence for a dynamic fault. Compatible firmware can restore these
        # measured profiles and references after a reset.
        image_count = self.capabilities.get("image_count", 0)
        start, stop = self.golden_image_range or (0, image_count)
        if not 0 <= start < stop <= image_count:
            raise ProtocolError("Invalid golden image range.")
        fields = {}
        if (start, stop) != (0, image_count):
            if not self.capabilities.get("scoped_golden"):
                raise ProtocolError("Firmware needs scoped golden; prepare/build/flash again before search.")
            fields = {"image_start": start, "image_count": stop - start}
        expected_ids = set(range(start, stop))
        expected = len(expected_ids)
        self._notify("golden_started", total=expected, attempt=attempt, max_attempts=attempts)
        self.clear_group()
        self._send("run_golden", **fields)
        result = {}
        profiles = {}
        deadline = time.monotonic() + max(self.cfg.boot_timeout_s, self.cfg.job_timeout_max_s)
        while True:
            event = self._read(deadline)
            if event.get("event") == "error":
                raise ProtocolError(event.get("msg", "Golden firmware error."))
            if event.get("event") == "op_profile":
                profiles[event.get("operator_index")] = dict(event)
            if event.get("event") == "result" and event.get("phase") == "golden":
                if event.get("status") != "ok":
                    raise ProtocolError("Golden inference failed.")
                try:
                    validate_output(event, required=self.output_vector_enabled)
                except ValueError as exc:
                    raise ProtocolError(str(exc)) from exc
                image = event.get("image_id")
                if type(image) is not int or image not in expected_ids:
                    raise ProtocolError("Invalid golden image ID.")
                if image in result:
                    raise ProtocolError("Duplicate golden image.")
                if any(type(event.get(k)) is not int or event[k] < 0 for k in ("label", "pred_class")):
                    raise ProtocolError("Invalid golden label/prediction.")
                identity = (event["label"], event["pred_class"])
                if ((image in observed and observed[image] != identity)
                        or (self.golden_reference is not None and image in self.golden_reference
                            and self.golden_reference[image] != identity)):
                    raise ProtocolError("Golden prediction/label changed after recovery or retry; stop this experiment.")
                observed[image] = identity
                result[image] = event
                self._notify("golden_image_completed", completed=len(result),
                             total=expected)
            if event.get("event") == "golden_done":
                break
        if not result or len(result) != expected:
            raise IncompleteGolden(len(result), expected, sorted(expected_ids - set(result)))
        reference = {i: (r["label"], r["pred_class"]) for i, r in result.items()}
        if self.golden_reference is not None and any(
                self.golden_reference[i] != value for i, value in reference.items() if i in self.golden_reference):
            raise ProtocolError("Golden prediction/label changed after recovery; stop this experiment.")
        self.golden_reference = {**(self.golden_reference or {}), **reference}
        self.golden = result
        self.operator_profiles = profiles
        if self.capabilities.get("golden_restore") == 1:
            try:
                self.golden_snapshot = GoldenSnapshot(result, profiles, self.firmware_hash, start, stop)
            except (ValueError, TypeError) as exc:
                self._notify("golden_cache_unavailable", reason=str(exc))
        self._notify("golden_completed", total=len(result))
        return result

    def set_group(self, faults):
        group = canonical_group(faults, self.combination_domain)
        from riftv.adaptive_search import group_domain
        actual_domain = group_domain(group) if self.combination_domain == "mixed" else self.combination_domain
        if actual_domain == "inter_operator" and not self.capabilities.get("inter_operator_pairs"):
            raise ProtocolError("Firmware has no experimental interoperator pair support.")
        if len(group) > self.capabilities.get("max_faults", 0):
            raise ProtocolError("Group exceeds the negotiated firmware capacity.")
        self.active_group = None
        gid = group_id(group)
        domain = {} if actual_domain == "intra_operator" else {"domain": actual_domain}
        seq = self._send("set_group", group_id=gid, faults=[asdict(f) for f in group], **domain)
        ack = self._wait("group_ack", seq, group_id=gid)
        if ack.get("accepted") is not True:
            raise ProtocolError("Dynamic group rejected.")
        self.active_group = (gid, group)

    def clear_group(self):
        self.active_group = None
        self._wait("clear_ack", self._send("clear_group"))

    def _recover(self, already_booted=False):
        identity = {k: v for k, v in self.capabilities.items() if k not in ("seq", "boot_id")}
        self.active_group = None
        self.golden = {}
        self.buffer.clear()
        self.pending_bytes.clear()
        self.discarding = False
        method = "natural_boot"
        if not already_booted:
            if self.recovery is None:
                raise ProtocolError("Device recovery is unavailable; observation recorded, session stopped.")
            method = self.recovery(self)
            if not method:
                raise ProtocolError("Device could not recover; session stopped.")
        self.handshake()
        if identity != {k: v for k, v in self.capabilities.items() if k not in ("seq", "boot_id")}:
            raise ProtocolError("Capabilities/model/dataset identity changed after recovery.")
        snapshot = self.golden_snapshot
        restored = False
        if snapshot is not None and self.capabilities.get("golden_restore") == 1:
            start, stop = self.golden_image_range or (0, self.capabilities.get("image_count", 0))
            if (snapshot.fields["image_start"], snapshot.fields["image_count"]) == (start, stop - start):
                seq = self._send("restore_golden", **snapshot.fields)
                # Rejected or missing restoration never unlocks a fault job.
                # A fresh complete golden is the bounded compatibility fallback.
                try:
                    ack = self._wait("golden_restored", seq)
                except TimeoutError:
                    ack = None
                except ProtocolError as exc:
                    if str(exc) not in ("invalid_golden_cache", "golden_cache_warmup_failed"):
                        raise
                    ack = None
                if ack is not None:
                    try:
                        snapshot.validate_ack(ack, seq, self.boot_id)
                    except ValueError as exc:
                        raise ProtocolError(str(exc)) from exc
                    self.golden = {i: dict(row) for i, row in snapshot.golden.items()}
                    self._notify("golden_restored", total=len(self.golden), reference_sha256=snapshot.sha256,
                                 profile_source="measured_golden", warmup_images=1)
                    restored = True
        if not restored:
            self.run_golden()
        return method

    def run_image(self, faults, image: int, injection_path="dynamic"):
        if injection_path not in ("dynamic", "static_single"):
            raise ProtocolError("Unknown injection path.")
        if injection_path == "static_single" and (
                self.capabilities.get("injection_equivalence") != 1 or len(faults) != 1):
            raise ProtocolError("Single-path diagnostic requires a singleton and compatible firmware.")
        group = canonical_group(faults, self.combination_domain)
        gid = group_id(group)
        golden = dict(self.golden.get(image, {}))
        if not golden:
            raise ProtocolError("Image has no audited golden reference.")
        start = time.monotonic()
        seq = None
        result = None
        ack = None
        dispatch_boot = self.boot_id
        try:
            if self.active_group != (gid, group):
                self.set_group(group)
            fields = {} if injection_path == "dynamic" else {"injection_path": injection_path}
            seq = self._send("run_dynamic", group_id=gid, img=image, **fields)
            result = self._wait("result", seq, group_id=gid, image_id=image)
            ack = self._wait("job_ack", seq, group_id=gid, image_id=image)
            if injection_path != "dynamic" and result.get("injection_path") != injection_path:
                raise ProtocolError("Firmware did not confirm the diagnostic injection path.")
            mask = result.get("applied_mask")
            if type(mask) is not int or not 0 <= mask < (1 << len(group)):
                raise ProtocolError("Invalid per-member application evidence.")
            if (result.get("fault_count", len(group)) != len(group)
                    or result.get("applied_count", mask.bit_count()) != mask.bit_count()):
                raise ProtocolError("Inconsistent per-member application counts.")
            if result.get("golden_pred_class") != golden["pred_class"] or result.get("label") != golden["label"]:
                raise ProtocolError("Dynamic result disagrees with the golden reference.")
            if result.get("status") not in ("ok", "invoke_failed"):
                raise ProtocolError("Unknown dynamic inference status.")
            if result["status"] == "ok" and (type(result.get("pred_class")) is not int or result["pred_class"] < 0):
                raise ProtocolError("Invalid dynamic prediction.")
            try:
                validate_output(result, required=self.output_vector_enabled and result["status"] == "ok")
                result.update(output_delta(golden, result))
                if "output_int8" in golden and "output_int8" in result:
                    for key in ("output_int8", "output_scale", "output_zero_point"):
                        result["golden_" + key] = golden[key]
            except ValueError as exc:
                raise ProtocolError(str(exc)) from exc
            return {**result, "dispatched": True, "result_seen": True, "job_ack_seen": bool(ack),
                    "boot_seen": False, "confirmed_crash": False,
                    "inferred": False, "recovery_method": "none", "elapsed_ms": (time.monotonic() - start) * 1000,
                    "timeout_ms": self.cfg.job_timeout_max_s * 1000}
        except (DeviceReset, TimeoutError, OSError) as exc:
            transport_error = isinstance(exc, OSError) and not isinstance(exc, TimeoutError)
            status = ("crash" if isinstance(exc, DeviceReset) else
                      "communication_error" if transport_error else "timeout")
            row = {"event": "result", "group_id": gid, "image_id": image, "seq": seq,
                   "boot_id": dispatch_boot, "observed_boot_id": self.boot_id,
                   "firmware_hash": self.firmware_hash,
                   "label": golden["label"], "golden_pred_class": golden["pred_class"],
                   "pred_class": result.get("pred_class", -1) if result else -1, "status": status,
                   "applied_mask": result.get("applied_mask", 0) if result else 0,
                   "application_evidence": "result" if result else "unknown",
                   "dispatched": seq is not None, "inferred": False,
                   "confirmed_crash": isinstance(exc, DeviceReset) and seq is not None,
                   "reset_evidence": getattr(exc, "boot_event", None),
                   "fault_causality": "unproven", "recovery_method": "none",
                   "result_seen": result is not None, "job_ack_seen": bool(ack),
                   "boot_seen": isinstance(exc, DeviceReset),
                   "elapsed_ms": (time.monotonic() - start) * 1000,
                   "timeout_ms": self.cfg.job_timeout_max_s * 1000}
            # Record a failed attempt BEFORE recovery, even if recovery fails.
            self.log({"direction": "audit", **row})
            if transport_error or seq is None:
                error = CommunicationError(f"{status} outside a confirmed inference outcome: {exc}")
                error.observation = row
                raise error from exc
            recovery_start = time.monotonic()
            self._notify("recovery_started", image=image, status=status,
                         group_id=gid, seq=seq, confirmed_crash=row["confirmed_crash"], reason=f"{status}: {exc}")
            try:
                row["recovery_method"] = self._recover(isinstance(exc, DeviceReset))
            except (ProtocolError, TimeoutError, OSError) as recovery_error:
                row["recovery_elapsed_s"] = time.monotonic() - recovery_start
                self.log({"direction": "audit", **row, "recovery_failed": True})
                self._notify("recovery_failed", reason=str(recovery_error), elapsed_s=row["recovery_elapsed_s"])
                error = ProtocolError(f"Recovery failed: {recovery_error}")
                error.observation = {**row, "recovery_failed": True}
                raise error from recovery_error
            row["recovery_elapsed_s"] = time.monotonic() - recovery_start
            self._notify("recovery_completed", method=row["recovery_method"], elapsed_s=row["recovery_elapsed_s"])
            return row
        except ProtocolError as exc:
            exc.observation = {
                "event": "result", "group_id": gid, "image_id": image, "seq": seq,
                "boot_id": dispatch_boot, "firmware_hash": self.firmware_hash,
                "label": golden["label"], "golden_pred_class": golden["pred_class"],
                "pred_class": result.get("pred_class", -1) if result else -1,
                "status": "protocol_error", "error": str(exc),
                "applied_mask": result.get("applied_mask", 0) if result else 0,
                "dispatched": seq is not None, "inferred": False,
                "result_seen": result is not None, "job_ack_seen": bool(ack)}
            raise
