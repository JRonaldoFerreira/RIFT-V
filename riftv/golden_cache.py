"""Reuse measured golden references and operator timing after a device reboot."""
from __future__ import annotations

import hashlib
import json


class GoldenSnapshot:
    def __init__(self, golden, profiles, firmware_hash, start, stop):
        if (not isinstance(firmware_hash, str) or len(firmware_hash) != 64
                or any(c not in "0123456789abcdef" for c in firmware_hash)):
            raise ValueError("Golden cache requires an identified firmware")
        if not 0 <= start < stop or stop - start > 1024 or set(golden) != set(range(start, stop)):
            raise ValueError("Golden cache requires a complete image range")
        self.golden = {i: dict(row) for i, row in golden.items()}
        for row in self.golden.values():
            if (row.get("status") != "ok" or type(row.get("pred_class")) is not int
                    or not 0 <= row["pred_class"] <= 65535):
                raise ValueError("Golden cache requires successful measured predictions")
        entries = []
        for op, row in sorted(profiles.items()):
            mean, samples = row.get("mean_duration_us"), row.get("samples")
            if (type(op) is not int or not 0 <= op < 32 or type(mean) is not int
                    or type(samples) is not int or not 0 < mean <= 2147483647
                    or not 0 < samples <= 2147483647):
                raise ValueError("Golden cache requires valid measured operator profiles")
            entries.append([op, mean, samples])
        if not entries:
            raise ValueError("Golden cache has no measured operator profiles")
        self.fields = {"firmware_hash": firmware_hash, "image_start": start, "image_count": stop - start,
                       "profiles": entries,
                       "predictions_hex": "".join(f"{golden[i]['pred_class']:04x}" for i in range(start, stop))}
        encoded = json.dumps({"cmd": "restore_golden", "seq": 2147483647, **self.fields}, separators=(",", ":"))
        if len(encoded.encode()) + 1 > 4096:
            raise ValueError("Golden cache exceeds the firmware command limit")
        self.sha256 = hashlib.sha256(encoded.encode()).hexdigest()

    def validate_ack(self, event, seq, boot_id):
        expected = {"event": "golden_restored", "seq": seq, "boot_id": boot_id,
                    "firmware_hash": self.fields["firmware_hash"],
                    "image_start": self.fields["image_start"], "image_count": self.fields["image_count"],
                    "profile_count": len(self.fields["profiles"]), "warmup_images": 1,
                    "warmup_image": self.fields["image_start"],
                    "warmup_pred_class": self.golden[self.fields["image_start"]]["pred_class"]}
        if boot_id is None or any(event.get(key) != value for key, value in expected.items()):
            raise ValueError("Golden restore acknowledgement disagrees with the measured cache/firmware/boot")
