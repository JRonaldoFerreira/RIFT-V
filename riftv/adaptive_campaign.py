"""Adaptive lifecycle, frozen data splits, provenance and experiment artifacts."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from riftv.adaptive_protocol import DeviceReset, DynamicClient, ProtocolError, PROTOCOL_VERSION
from riftv.adaptive_search import AdaptiveSearch, RegisterFault, canonical_group, signature
from riftv.adaptive_sfi import import_sfi, labels_from_subset, sha256, split_images
from riftv.targeted_metrics import targeted_metrics


def _write(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _append(path: Path, row):
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, allow_nan=False) + "\n")


class AdaptiveCampaign:
    def __init__(self, cfg, out_dir: Path, client: DynamicClient | None = None):
        cfg.adaptive.validate(cfg.campaign)
        if not cfg.adaptive.enabled:
            raise ValueError("Enable adaptive.enabled in a RegisterFI YAML first.")
        self.cfg, self.out = cfg, Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.client = client
        self.owns_client = client is None
        self.split = split_images(cfg)
        split_path = self.out / "dataset_split.json"
        if split_path.exists() and json.loads(split_path.read_text(encoding="utf-8")) != self.split:
            raise ValueError("Frozen dataset split changed. Use a new run directory.")
        _write(split_path, self.split)

    def audit(self):
        import_sfi(self.cfg, self.out, self.split, strict=False)
        return self.out / "sfi_source_manifest.json"

    def _connect(self):
        if self.client is None:
            from riftv.uart import _open_port_after_reset, _resolve_reset_flag
            serial_cfg = self.cfg.serial
            port = serial_cfg.run_port or serial_cfg.port
            stream = _open_port_after_reset(port, serial_cfg.baud, _resolve_reset_flag(serial_cfg), serial_cfg.transport)
            if stream is None:
                raise ProtocolError(f"Cannot open adaptive serial port {port}")
            stream.timeout = 0.1
            self.client = DynamicClient(stream, serial_cfg, self._log, self._recover)
        else:
            self.client.log = self._log
        self.client.handshake()
        self.client.clear_group()
        golden = self.client.run_golden()
        labels = labels_from_subset(self.cfg.subset_npz_path)
        if set(golden) != set(range(len(labels))) or any(golden[i]["label"] != int(labels[i]) for i in golden):
            raise ProtocolError("Compiled image IDs/labels differ from the configured NPZ.")
        caps = self.client.capabilities
        for key, path in (("model_sha256", self.cfg.tflite_path), ("subset_sha256", self.cfg.subset_npz_path)):
            if caps.get(key) != sha256(path):
                raise ProtocolError(f"Compiled firmware {key} differs from YAML data. Prepare/build/flash again.")
        if caps.get("fault_duration") != self.cfg.campaign.fault_duration:
            raise ProtocolError("Compiled fault duration differs from YAML.")
        for name, ids in self.split.items():
            if name not in ("search", "holdout"):
                continue
            eligible = [golden[i] for i in ids if golden[i]["pred_class"] == golden[i]["label"]]
            if not any(r["label"] == self.cfg.adaptive.source_class for r in eligible) or not any(
                r["label"] != self.cfg.adaptive.source_class for r in eligible
            ):
                raise ProtocolError(f"No golden-correct source/control eligibility in {name} split.")
        context_data = {"config": asdict(self.cfg.adaptive), "split": self.split,
                        "firmware_hash": self.client.firmware_hash, "capabilities": {
                            k: v for k, v in caps.items() if k not in ("seq", "boot_id")},
                        "source": sha256(self.out / "sfi_source_manifest.json"),
                        "model_sha256": sha256(self.cfg.tflite_path),
                        "campaign": asdict(self.cfg.campaign),
                        "configured_firmware": asdict(self.cfg.firmware),
                        "host_code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in (
                            "adaptive_campaign.py", "adaptive_search.py", "adaptive_protocol.py",
                            "adaptive_sfi.py", "targeted_metrics.py", "config.py")},
                        "golden_identity": [[i, golden[i]["label"], golden[i]["pred_class"]] for i in sorted(golden)]}
        self.context = hashlib.sha256(json.dumps(context_data, sort_keys=True).encode()).hexdigest()
        manifest_path = self.out / "manifest.json"
        manifest = {"context": self.context, **context_data, "protocol_version": PROTOCOL_VERSION,
                    "serial": asdict(self.cfg.serial), "firmware_identity": "ESP-IDF app ELF SHA256",
                    "ranking_is_exploratory": True, "hil_executed": self.owns_client,
                    "backend": "serial" if self.owns_client else "injected_client"}
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8"))["context"] != self.context:
            raise ValueError("Adaptive session context changed. Use a new run directory.")
        _write(self.out / "golden.json", list(golden.values()))
        if self.cfg._config_path:
            manifest["yaml_sha256"] = sha256(self.cfg._config_path)
            (self.out / "config.yaml").write_bytes(self.cfg._config_path.read_bytes())
        _write(manifest_path, manifest)

    def _log(self, event):
        _append(self.out / "protocol.jsonl", {"host_time_ns": time.time_ns(), **event})

    def _recover(self, client):
        import serial
        from riftv.uart import _attempt_chip_reset
        cfg = self.cfg.serial
        port = cfg.run_port or cfg.port
        client.stream.close()
        old_boot = client.boot_id
        def verify(timeout):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    if not client.stream.is_open:
                        client.stream = serial.Serial(port, cfg.baud, timeout=0.1)
                    event = client._read(deadline)
                    if event.get("event") == "boot" and event.get("boot_id") != old_boot:
                        return True
                except DeviceReset:
                    return True
                except (OSError, serial.SerialException):
                    client.stream.close()
                except TimeoutError:
                    break
            client.stream.close()
            return False
        if verify(min(35., cfg.job_timeout_max_s)):
            return "natural_boot"
        for _ in range(cfg.max_hang_recoveries):
            method = _attempt_chip_reset(port, cfg.baud, cfg.transport, verify)
            if method:
                return method
        return None

    def _evaluate(self, group, phase="search"):
        start = time.monotonic()
        evaluation_id = uuid.uuid4().hex
        rows = []
        for image in self.split[phase]:
            try:
                result = self.client.run_image(group, image)
            except ProtocolError as exc:
                # A failed recovery/protocol check must survive even though the
                # group is deliberately NOT committed to the score cache.
                label, golden = self.client.golden_reference[image]
                _append(self.out / "observations.jsonl", {
                    "event": "result", "evaluation_phase": phase, "evaluation_id": evaluation_id,
                    "group_signature": signature(group), "image_id": image,
                    "label": label, "golden_pred_class": golden, "pred_class": -1,
                    "status": "protocol_error", "error": str(exc), "applied_mask": 0,
                    "dispatched": True, "inferred": False, "result_seen": False,
                    "job_ack_seen": False, "seq": self.client.seq, "boot_id": self.client.boot_id,
                    "firmware_hash": self.client.firmware_hash})
                raise
            row = {**result, "evaluation_phase": phase,
                   "group_signature": signature(group), "evaluation_id": evaluation_id, "repetition": 0}
            rows.append(row)
            _append(self.out / "observations.jsonl", row)
        self.client.clear_group()
        metrics = targeted_metrics(rows, self.cfg.adaptive.source_class, self.cfg.adaptive.target_class, len(group))
        return {**metrics, "evaluation_id": evaluation_id, "elapsed_s": time.monotonic() - start,
                "device_execution_us": sum(r.get("device_execution_us", 0) for r in rows),
                "device_timed_inferences": sum("device_execution_us" in r for r in rows),
                "recoveries": sum(r.get("recovery_method") != "none" for r in rows)}

    def _exports(self, search):
        scores = []
        curve = []
        for method, keys in search.methods.items():
            best = 0.
            best_feasible = 0.
            for n, key in enumerate(keys, 1):
                score = search.cache[key]
                best = max(best, score["asr_integral"])
                if score["constraints_satisfied"]:
                    best_feasible = max(best_feasible, score["asr_integral"])
                scores.append({"method": method, "signature": key, **score})
                curve.append({"method": method, "evaluation": n, "best_asr_integral": best,
                              "best_feasible_asr_integral": best_feasible,
                              "group_id": score["group_id"], "preservation_integral": score["preservation_integral"],
                              "availability": score["availability"]})
        pd.DataFrame(scores).to_csv(self.out / "scores.csv", index=False)
        pd.DataFrame(curve).to_csv(self.out / "score_vs_evaluations.csv", index=False)
        rows = [json.loads(line) for line in (self.out / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
        pd.DataFrame(rows).to_csv(self.out / "observations.csv", index=False)

    def search(self, pilot=False):
        if (self.out / "holdout_report.json").exists():
            raise ValueError("Holdout already evaluated. Frozen experiment cannot resume optimization.")
        pool = import_sfi(self.cfg, self.out, self.split, strict=not pilot)
        if not pool:
            raise ValueError("No valid SFI seeds for pilot/search.")
        if pilot:
            # Protocol pilot still uses real SFI coordinates; incomplete historical
            # provenance is explicitly retained in the audit and not used for search.
            pool = pool[:self.cfg.adaptive.candidate_pool_size]
        try:
            self._connect()
            search = AdaptiveSearch(self.cfg.adaptive, pool, self._evaluate, self.out, self.context)
            if pilot:
                groups = [(pool[0],)]
                for f in pool[1:]:
                    try:
                        groups.append(canonical_group((pool[0], f)))
                        break
                    except ValueError:
                        continue
                if len(groups) < 2 and len(pool) >= 2:
                    groups.append((pool[1],))
                if len(groups) != 2:
                    raise ValueError("Pilot requires at least two distinct SFI-derived configurations.")
                for group in groups:
                    search._one(group, "pilot")
                self._exports(search)
                return self.out / "scores.csv"
            winners = {"beam": search.run("beam")}
            for seed in self.cfg.adaptive.random_seeds:
                winners[f"random:{seed}"] = search.run("random", seed)
            exhaustive_size = len(pool) + (sum(
                (f.op, f.slot, f.slots) == (g.op, g.slot, g.slots)
                for i, f in enumerate(pool) for g in pool[i + 1:]
            ) if self.cfg.adaptive.max_group_size == 2 else 0)
            if exhaustive_size <= self.cfg.adaptive.max_group_evaluations:
                winners["exhaustive_reduced"] = search.run("exhaustive")
            singles = [k for k, v in search.cache.items() if v["group_size"] == 1]
            winners["best_single"] = search.cache[search._best(singles)[0]]
            _write(self.out / "best_group.json", {"context": self.context, "frozen": True,
                                                  "selected": winners, "holdout_used_for_selection": False})
            self._exports(search)
            # Count real transmissions as well as committed cache entries: a
            # resumed partial evaluation must not disappear from hardware cost.
            with (self.out / "protocol.jsonl").open(encoding="utf-8") as fh:
                dispatched = sum(event.get("direction") == "tx" and event.get("cmd") == "run_dynamic"
                                 for event in (json.loads(line) for line in fh))
            with (self.out / "observations.jsonl").open(encoding="utf-8") as fh:
                recoveries = sum(event.get("recovery_method") not in (None, "none")
                                 for event in (json.loads(line) for line in fh))
            requests = [json.loads(line) for line in (self.out / "candidates.jsonl").read_text(
                encoding="utf-8").splitlines()]
            method_costs = {}
            for method, keys in search.methods.items():
                events = [event for event in requests if event["method"] == method
                          and event["signature"] in keys]
                method_costs[method] = {
                    "requested_group_evaluations": len(keys),
                    "hardware_group_evaluations": sum(not event["cached"] for event in events),
                    "cache_reuses": sum(event["cached"] for event in events),
                    "budget": self.cfg.adaptive.max_group_evaluations,
                }
            _write(self.out / "comparison.json", {
                "unique_groups_measured": len(search.cache),
                "dispatched_inferences": dispatched,
                "committed_dispatched_inferences": sum(v["dispatched"] for v in search.cache.values()),
                "group_elapsed_s": sum(v["elapsed_s"] for v in search.cache.values()),
                "group_elapsed_scope": "committed evaluations; interrupted attempts remain in protocol/observation logs",
                "device_execution_us": sum(v.get("device_execution_us", 0) for v in search.cache.values()),
                "device_timed_inferences": sum(v.get("device_timed_inferences", 0) for v in search.cache.values()),
                "recoveries": recoveries,
                "initial_sfi_cost": json.loads((self.out / "sfi_source_manifest.json").read_text(encoding="utf-8"))["counts"],
                "methods": {k: {"group_evaluations": len(search.methods.get(
                    "exhaustive" if k == "exhaustive_reduced" else k, [])), "best": v} for k, v in winners.items()},
                "method_costs": method_costs,
                "shared_observation_cache": True,
                "cache_policy": "Each distinct group counts against each method's request budget, "
                                "including cache hits; hardware and cache costs are separate.",
                "minimum_claim": "smallest group found within examined domain/budget",
                "eligible_pool": [asdict(f) for f in pool],
                "exhaustive_domain_size": exhaustive_size,
                "exhaustive_domain": "all singles and same-operator-and-slot pairs in eligible_pool",
                "exhaustive_complete": len(search.methods.get("exhaustive", [])) == exhaustive_size})
            return self.out / "best_group.json"
        finally:
            if self.owns_client and self.client:
                self.client.stream.close()

    def evaluate(self):
        frozen_path = self.out / "best_group.json"
        if not frozen_path.exists():
            raise ValueError("Run adaptive-search and freeze groups before holdout evaluation.")
        report_path = self.out / "holdout_report.json"
        if report_path.exists():
            return report_path
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        import_sfi(self.cfg, self.out, self.split, strict=True)
        try:
            self._connect()
            if frozen["context"] != self.context or not frozen.get("frozen"):
                raise ValueError("Frozen winner context does not match this firmware/data/config.")
            measured, report = {}, {}
            for method, winner in frozen["selected"].items():
                group = canonical_group(RegisterFault(**f) for f in winner["faults"])
                key = signature(group)
                if key not in measured:
                    measured[key] = self._evaluate(group, "holdout")
                report[method] = {"faults": winner["faults"], **measured[key]}
            _write(report_path, {"context": self.context, "selected_groups_sha256": sha256(frozen_path),
                                 "holdout_image_ids": self.split["holdout"], "methods": report,
                                 "intervals_are_descriptive": True})
            observations = [json.loads(line) for line in (self.out / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
            pd.DataFrame(observations).to_csv(self.out / "observations.csv", index=False)
            return report_path
        finally:
            if self.owns_client and self.client:
                self.client.stream.close()
