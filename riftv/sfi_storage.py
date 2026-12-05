"""Opt-in durable conventional-SFI ledger; unobserved jobs stay pending."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from riftv.adaptive_sfi import sha256
from riftv.adaptive_storage import atomic_write_json
from riftv.targeted_metrics import truth


class SfiLedger:
    def __init__(self, directory, identity, fault_ids, image_count):
        self.out = Path(directory)
        self.out.mkdir(parents=True, exist_ok=True)
        self.path = self.out / "results.jsonl"
        self.checkpoint = self.out / "sfi_checkpoint.json"
        self.identity = identity
        self.fault_ids = list(map(int, fault_ids))
        self.fault_id_set = set(self.fault_ids)
        self.image_count = image_count
        self.done, self.golden = set(), {}
        self.digest = hashlib.sha256()
        self.bytes = self.new_records = 0
        self.crashes = 0
        old = json.loads(self.checkpoint.read_text(encoding="utf-8")) if self.checkpoint.exists() else None
        if old and old["identity"] != identity:
            raise ValueError("SFI resume identity changed (firmware/model/dataset/population/config/host)")
        if old and (old["fault_ids_in_firmware_order"] != self.fault_ids or old["images"] != image_count):
            raise ValueError("SFI resume fault order/image count changed")
        if self.path.exists() and self.path.stat().st_size and not old:
            raise ValueError("Existing SFI log has no verified checkpoint; use a new run directory")
        if not self.path.exists() and (not old or old["log_bytes"] == 0):
            self.path.touch()
        if old:
            with self.path.open("rb") as stream:
                prefix = hashlib.sha256()
                left = old["log_bytes"]
                while left:
                    block = stream.read(min(1024 * 1024, left))
                    if not block:
                        raise ValueError("SFI log shorter than committed checkpoint")
                    prefix.update(block)
                    left -= len(block)
                if prefix.hexdigest() != old["log_prefix_sha256"]:
                    raise ValueError("SFI log integrity mismatch")
                stream.seek(0)
                while line := stream.readline():
                    try:
                        if not line.endswith(b"\n"):
                            raise ValueError("torn final record")
                        row = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        if stream.read(1) or self.bytes < old["log_bytes"]:
                            raise ValueError("Corrupt committed SFI log")
                        # Preserve the exact interrupted tail for audit, then retry its job.
                        tail = self.out / f"interrupted_tail_{self.bytes}.bin"
                        tail.write_bytes(line)
                        break
                    self._observe(row)
                    self.digest.update(line)
                    self.bytes += len(line)
            if self.path.stat().st_size != self.bytes:
                with self.path.open("r+b") as stream:
                    stream.truncate(self.bytes)
        self.save()

    def _observe(self, row):
        if row.get("event") != "result":
            return
        if row.get("phase") == "golden":
            image, pred = int(row["image_id"]), int(row["pred_class"])
            if image in self.golden and self.golden[image] != pred:
                raise ValueError("Golden changed during conventional SFI resume/recovery")
            self.golden[image] = pred
        elif row.get("phase") == "fault" and not truth(row.get("inferred", False)):
            pair = (int(row["fault_id"]), int(row["image_id"]))
            if pair[0] not in self.fault_id_set or not 0 <= pair[1] < self.image_count:
                raise ValueError("SFI observation outside frozen population")
            if pair in self.done:
                raise ValueError("Duplicate observed SFI pair")
            self.done.add(pair)
            self.crashes += row.get("status") in ("crash", "fatal_hang")

    def append(self, row):
        # Preserve inferred evidence without presenting it as a physical result.
        if row.get("phase") == "fault" and truth(row.get("inferred", False)):
            row = {**row, "event": "_inferred_result"}
        line = (json.dumps(row, allow_nan=False) + "\n").encode("utf-8")
        previous_golden = dict(self.golden) if row.get("phase") == "golden" else None
        previous_crashes = self.crashes
        self._observe(row)
        try:
            with self.path.open("ab") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
        except OSError:
            if previous_golden is not None:
                self.golden = previous_golden
            self.crashes = previous_crashes
            if row.get("event") == "result" and row.get("phase") == "fault":
                self.done.discard((int(row["fault_id"]), int(row["image_id"])))
            # Do not advance a checkpoint over a possibly partial record.
            raise
        self.digest.update(line)
        self.bytes += len(line)
        self.new_records += 1
        if self.new_records % 1000 == 0:
            self.save()

    def pending(self):
        return [(fi, i) for fi, fid in enumerate(self.fault_ids) for i in range(self.image_count)
                if (fid, i) not in self.done]

    def save(self):
        # Range compression retains an exact, inspectable list of pending jobs.
        pending = {}
        for fi, image in self.pending():
            ranges = pending.setdefault(str(fi), [])
            if ranges and ranges[-1][1] == image:
                ranges[-1][1] = image + 1
            else:
                ranges.append([image, image + 1])
        atomic_write_json(self.checkpoint, {"schema_version": 1, "identity": self.identity,
            "fault_ids_in_firmware_order": self.fault_ids, "images": self.image_count,
            "total_pairs": len(self.fault_ids) * self.image_count, "physically_observed_pairs": len(self.done),
            "pending_pairs": len(self.fault_ids) * self.image_count - len(self.done),
            "pending_image_ranges_by_fault_index": pending, "ranges": "half-open [start,end)",
            "observed_crashes": self.crashes, "golden_images_observed": len(self.golden),
            "log_bytes": self.bytes, "log_prefix_sha256": self.digest.hexdigest(),
            "interrupted_job_policy": "Uncommitted jobs may be redispatched; only committed physical observations count"})


def sfi_identity(cfg, out):
    out = Path(out)
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    artifacts = {"model_sha256": cfg.tflite_path, "subset_sha256": cfg.subset_npz_path,
                 "selected_faults_sha256": out / "selected_register_faults.csv",
                 "firmware_sha256": out / "firmware.bin", "firmware_file_elf_sha256": out / "firmware.elf",
                 "config_sha256": out / "config.yaml"}
    for field, path in artifacts.items():
        if not path.is_file() or m.get(field) != sha256(path):
            raise ValueError(f"SFI identity/artifact mismatch: {field}; prepare/build/flash this campaign first")
    if cfg._config_path and sha256(cfg._config_path) != m["config_sha256"]:
        raise ValueError("Current SFI YAML differs from frozen run")
    if not m.get("flash_completed_utc"):
        raise ValueError("No recorded flash for this balanced SFI firmware")
    return {**{k: m[k] for k in artifacts}, "fault_duration": cfg.campaign.fault_duration,
            "host_sha256": {name: sha256(Path(__file__).parent / name) for name in
                            ("sfi_storage.py", "uart.py", "population.py", "headers.py", "targeted_metrics.py",
                             "config.py", "experiment.py", "builder.py", "balanced_dataset.py", "sfi_plan.py")}}
