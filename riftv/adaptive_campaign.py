"""Discovery/search and independent validation with frozen groups and provenance."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict
from functools import wraps
from pathlib import Path

import pandas as pd

from riftv.adaptive_protocol import DeviceReset, DynamicClient, ProtocolError, PROTOCOL_VERSION
from riftv.adaptive_progress import AdaptiveProgress
from riftv.adaptive_search import AdaptiveSearch, RegisterFault, canonical_group, signature, GroupDomain, comparison_pool, validate_search_budget
from riftv.adaptive_sfi import import_sfi, labels_from_subset, sha256, split_images, EXPERIMENT_PROTOCOL
from riftv.targeted_metrics import targeted_metrics, truth
from riftv.adaptive_storage import atomic_write_json, storage_compatible_context
from riftv.output_metrics import summarize_outputs, targeted_output_metrics


def _write(path: Path, obj):
    atomic_write_json(path, obj)


def _append(path: Path, row):
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, allow_nan=False) + "\n")


def _observed(operation):
    """Cover all preliminary work and always release presentation/owned serial."""
    @wraps(operation)
    def run(self, *args, **kwargs):
        try:
            self.progress.start(self.out)
            self.progress.validated_checkpoint = False
            self._notify("phase_started", phase=operation.__name__)
            return operation(self, *args, **kwargs)
        except BaseException as exc:
            self.progress.interrupted(f"{type(exc).__name__}: {exc}", self.out)
            self.progress.failure_reported = True
            raise
        finally:
            self.progress.close()
            if self.owns_client and self.client and not getattr(self, "_retain_client", False):
                self.client.stream.close()
    return run


class AdaptiveCampaign:
    def __init__(self, cfg, out_dir: Path, client: DynamicClient | None = None,
                 progress: AdaptiveProgress | None = None):
        self.cfg, self.out = cfg, Path(out_dir)
        self.client = client
        self.owns_client = client is None
        self.progress = (progress if progress is not None else
                         AdaptiveProgress(cfg.adaptive_progress.mode, cfg.adaptive_progress.interval_s))
        try:
            self.progress.start()
            self._notify("phase_started", phase="[INIT] Checking run directory and existing SFI artifacts")
            self.progress.attach_log(self.out)
            self._initialize()
        except BaseException as exc:
            self.progress.interrupted(f"{type(exc).__name__}: {exc}", self.out)
            self.progress.failure_reported = True
            raise
        finally:
            self.progress.close()

    def _initialize(self):
        cfg = self.cfg
        cfg.adaptive.validate(cfg.campaign)
        if not cfg.adaptive.enabled:
            raise ValueError("Enable adaptive.enabled in a RegisterFI YAML first.")
        self.out.mkdir(parents=True, exist_ok=True)
        # Reject historical runs before writing any audit, split or manifest.
        manifest_path = self.out / "manifest.json"
        previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        if ((previous is not None and previous.get("experiment_protocol") != EXPERIMENT_PROTOCOL)
                or (self.out / "holdout_report.json").exists()
                or (self.out / "holdout_evaluation_cache.json").exists()):
            raise ValueError("Legacy holdout experiment: preserve historical artifacts and use a NEW run directory.")
        self._notify("phase_started", phase="[DATASET] Preparing discovery split and verifying hashes")
        self.split = split_images(cfg)
        split_path = self.out / "dataset_split.json"
        if split_path.exists() and json.loads(split_path.read_text(encoding="utf-8")) != self.split:
            raise ValueError("Frozen discovery dataset/protocol changed. Use a new run directory.")
        _write(split_path, self.split)

    @_observed
    def audit(self):
        import_sfi(self.cfg, self.out, self.split, strict=False, progress=self.progress.callback)
        return self.out / "sfi_source_manifest.json"

    def _connect(self):
        if self.cfg.adaptive.workflow.enabled and getattr(self, "_workflow_connected", False):
            return
        self._workflow_phase = "golden_search"
        protocol_path = self.out / "protocol.jsonl"
        if protocol_path.exists():
            telemetry = [json.loads(line) for line in protocol_path.read_text(encoding="utf-8").splitlines()]
            self._notify("telemetry_restored", events=[r for r in telemetry if r.get("direction") == "telemetry"],
                         physical_group_ids=list({r["group_id"] for r in telemetry
                             if r.get("direction") == "tx" and r.get("cmd") == "run_dynamic"}))
        self._notify("phase_started", phase="Connecting and negotiating hardware")
        from riftv.adaptive_validation import validation_data
        self._notify("phase_started", phase="Checking independent dataset and identity")
        validation = validation_data(self.cfg)
        if self.client is None:
            from riftv.uart import _open_port_after_reset, _resolve_reset_flag
            serial_cfg = self.cfg.serial
            port = serial_cfg.run_port or serial_cfg.port
            self._notify("hardware_status", detail=f"Opening {port}; initializing serial communication")
            stream = _open_port_after_reset(port, serial_cfg.baud, _resolve_reset_flag(serial_cfg), serial_cfg.transport)
            if stream is None:
                raise ProtocolError(f"Cannot open adaptive serial port {port}")
            self.client = DynamicClient(stream, serial_cfg, self._log, self._recover)
            stream.timeout = 0.1
        else:
            self.client.log = self._log
        self.client.progress = self.progress.callback
        self.client.required_max_faults = self.cfg.adaptive.max_group_size
        self.client.combination_domain = self.cfg.adaptive.combination_domain
        self.client.handshake()
        if self.cfg.adaptive.output_vector:
            self.client.configure_diagnostics(True)
        self.client.clear_group()
        labels = labels_from_subset(self.cfg.subset_npz_path)
        self.discovery_count = len(labels)
        self.validation_manifest = None
        if validation is not None:
            _, validation_labels, _, self.validation_manifest = validation
            self.split["validation"] = list(range(len(labels), len(labels) + len(validation_labels)))
        self._notify("hardware_status", detail="Verifying compiled firmware, model and dataset identity")
        caps = self.client.capabilities
        if self.cfg.adaptive.combination_domain == "mixed" and (
                caps.get("inter_operator_pairs") != 1 or caps.get("injection_state_version") != 2):
            raise ProtocolError("Mixed comparison requires rebuilt firmware with validated pair/state semantics (injection_state_version=2).")
        expected_count = len(labels) + len(self.split.get("validation", []))
        if caps.get("image_count") != expected_count:
            raise ProtocolError("Compiled image count differs from the configured NPZ datasets.")
        expected_validation = self.validation_manifest["subset_sha256"] if self.validation_manifest else ""
        if caps.get("validation_sha256", "") != expected_validation:
            raise ProtocolError("Compiled validation dataset differs from YAML; prepare/build/flash again.")
        for key, path in (("model_sha256", self.cfg.tflite_path), ("subset_sha256", self.cfg.subset_npz_path)):
            if caps.get(key) != sha256(path):
                raise ProtocolError(f"Compiled firmware {key} differs from YAML data. Prepare/build/flash again.")
        if caps.get("fault_duration") != self.cfg.campaign.fault_duration:
            raise ProtocolError("Compiled fault duration differs from YAML.")
        self._notify("phase_started", phase="Checking golden reference (discovery only)")
        self.client.golden_image_range = (0, len(labels))
        golden = self.client.run_golden()
        if set(golden) != set(range(len(labels))) or any(golden[i]["label"] != int(labels[i]) for i in golden):
            raise ProtocolError("Compiled image IDs/labels differ from the configured NPZ.")
        eligible = [golden[i] for i in self.split["search"] if golden[i]["pred_class"] == golden[i]["label"]]
        if not any(r["label"] == self.cfg.adaptive.source_class for r in eligible) or not any(
            r["label"] != self.cfg.adaptive.source_class for r in eligible
        ):
            raise ProtocolError("No golden-correct source/control eligibility in discovery.")
        self._notify("phase_started", phase="Validating experiment context and resume compatibility")
        context_data = {"experiment_protocol": EXPERIMENT_PROTOCOL,
                        "yaml_sha256": sha256(self.cfg._config_path) if self.cfg._config_path else None,
                        "config": asdict(self.cfg.adaptive), "split": self.split,
                        "validation_dataset": self.validation_manifest,
                        "firmware_hash": self.client.firmware_hash, "capabilities": {
                            k: v for k, v in caps.items() if k not in ("seq", "boot_id")},
                        "source": sha256(self.out / "sfi_source_manifest.json"),
                        "model_sha256": sha256(self.cfg.tflite_path),
                        "campaign": asdict(self.cfg.campaign),
                        "configured_firmware": asdict(self.cfg.firmware),
                        "host_code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in (
                            "adaptive_campaign.py", "adaptive_search.py", "adaptive_protocol.py",
                            "adaptive_sfi.py", "targeted_metrics.py", "config.py",
                            "adaptive_validation.py", "paired_comparison.py", "adaptive_storage.py",
                              "balanced_dataset.py", "transition_discovery.py", "combinatorial_metrics.py",
                              "golden_cache.py", "output_metrics.py", "adaptive_comparison.py",
                              "adaptive_workflow.py", "adaptive_diagnostics.py", "scientific_report.py")},
                        "golden_identity": [[i, golden[i]["label"], golden[i]["pred_class"]] for i in sorted(golden)]}
        manifest_path = self.out / "manifest.json"
        previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        runtime_host = context_data["host_code_sha256"]
        context_data = storage_compatible_context(context_data, previous)
        from riftv.adaptive_compatibility import component_reference_compatible_context
        component_context = component_reference_compatible_context(context_data, previous, self.out)
        component_patch = component_context is not context_data
        context_data = component_context
        self.context = hashlib.sha256(json.dumps(context_data, sort_keys=True).encode()).hexdigest()
        manifest = {"context": self.context, **context_data, "protocol_version": PROTOCOL_VERSION,
                    "serial": asdict(self.cfg.serial), "firmware_identity": "ESP-IDF app ELF SHA256",
                    "ranking_is_exploratory": True, "hil_executed": self.owns_client,
                    "metric_schema_version": 3,
                    "incomplete_ranking": "below every complete evaluation; never selected for independent validation",
                    "backend": "serial" if self.owns_client else "injected_client"}
        if previous is not None and previous["context"] != self.context:
            restart = None
            if self.cfg.adaptive.workflow.enabled:
                from riftv.adaptive_workflow import archive_failed_gate_context
                restart = archive_failed_gate_context(self.out, context_data, previous)
            if restart is None:
                raise ValueError("Adaptive session context changed. Use a new run directory.")
            manifest["pre_search_restart"] = restart
            self._notify("hardware_status", detail="Archived failed consistency gate context; restarting diagnostics before search")
        elif previous is not None and "pre_search_restart" in previous:
            manifest["pre_search_restart"] = previous["pre_search_restart"]
        if runtime_host != context_data["host_code_sha256"]:
            key = "component_reference_compatibility" if component_patch else "observability_compatibility"
            manifest[key] = {
                "patch": "complete-component-references-v1" if component_patch else "adaptive-observability-v1",
                "context_preserved": True,
                "runtime_host_code_sha256": runtime_host}
        _write(self.out / "golden.json", list(golden.values()))
        if self.cfg.adaptive.output_vector:
            pd.DataFrame(golden.values()).to_csv(self.out / "golden_outputs.csv", index=False)
        if self.cfg._config_path:
            manifest["yaml_sha256"] = sha256(self.cfg._config_path)
            (self.out / "config.yaml").write_bytes(self.cfg._config_path.read_bytes())
        _write(manifest_path, manifest)
        if self.cfg.adaptive.workflow.enabled:
            from riftv.adaptive_workflow import minimum_diagnostic
            minimum_diagnostic(self)
            self._workflow_connected = True
        self._notify("phase_started", phase="Hardware and golden identity verified")

    def _notify(self, event, **fields):
        if event == "group_started":
            self._workflow_method = fields.get("method")
        self.progress({"event": event, **fields})

    def _search_event(self, event):
        self._notify(event["event"], **{k: v for k, v in event.items() if k != "event"})

    def _progress_header(self, phase, pool=None):
        fields = {}
        if pool is not None:
            domain = GroupDomain(comparison_pool(self.cfg.adaptive, pool), self.cfg.adaptive.max_group_size,
                                 self.cfg.adaptive.combination_domain)
            plan = {"pilot": 2} if phase == "pilot" else {
                **{method: self.cfg.adaptive.max_group_evaluations for method in self.cfg.adaptive.search_methods},
                **{f"random:{seed}": self.cfg.adaptive.max_group_evaluations
                   for seed in self.cfg.adaptive.random_seeds}}
            if phase != "pilot" and self.cfg.adaptive.exhaustive.enabled:
                plan["exhaustive"] = self.cfg.adaptive.exhaustive.max_group_evaluations
            fields = {"pool_size": len(domain.pool), "domain_size": domain.total, "plan": plan}
        self._notify("campaign_started", phase=phase, target=self.cfg.firmware.idf_target,
                     port=self.cfg.serial.run_port or self.cfg.serial.port,
                     transport=self.cfg.serial.transport, source=self.cfg.adaptive.source_class,
                     target_class=self.cfg.adaptive.target_class, max_size=self.cfg.adaptive.max_group_size,
                     images=len(self.split["search"]), crash_policy=asdict(self.cfg.adaptive.crash_policy),
                     golden_max_attempts=self.cfg.serial.adaptive_golden_max_attempts, **fields)

    def _log(self, event):
        if self.cfg.adaptive.workflow.enabled:
            event = {**event, "workflow_phase": getattr(self, "_workflow_phase", "connection"),
                     "workflow_method": getattr(self, "_workflow_method", None)}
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
        self._notify("hardware_status", detail=f"Reopening {port}; waiting for a fresh boot")
        if verify(min(35., cfg.job_timeout_max_s)):
            return "natural_boot"
        for _ in range(cfg.max_hang_recoveries):
            self._notify("hardware_status", detail=f"Resetting {port}; waiting for communication recovery")
            method = _attempt_chip_reset(port, cfg.baud, cfg.transport, verify)
            if method:
                return method
        return None

    def _evaluate(self, group, phase="search"):
        self._workflow_phase = phase
        self._notify("evaluation_started", phase=phase, total=len(self.split[phase]))
        start = time.monotonic()
        evaluation_id = uuid.uuid4().hex
        rows = []
        policy = self.cfg.adaptive.crash_policy
        consecutive = reboots = recoveries = communication = 0
        stop_reason = None
        images = self.split[phase]
        for index, image in enumerate(images):
            if policy.enabled and policy.max_evaluation_s is not None and time.monotonic() - start >= policy.max_evaluation_s:
                stop_reason = "max_evaluation_s"
                break
            try:
                result = self.client.run_image(group, image)
            except ProtocolError as exc:
                # A failed recovery/protocol check must survive even though the
                # group is deliberately NOT committed to the score cache.
                label, golden = self.client.golden_reference[image]
                observation = getattr(exc, "observation", {
                    "event": "result", "evaluation_phase": phase, "evaluation_id": evaluation_id,
                    "group_signature": signature(group), "image_id": image,
                    "label": label, "golden_pred_class": golden, "pred_class": -1,
                    "status": "protocol_error", "error": str(exc), "applied_mask": 0,
                    "dispatched": False, "inferred": False, "result_seen": False,
                    "job_ack_seen": False, "seq": self.client.seq, "boot_id": self.client.boot_id,
                    "firmware_hash": self.client.firmware_hash})
                _append(self.out / "observations.jsonl", {**observation, "evaluation_phase": phase,
                    "evaluation_id": evaluation_id, "group_signature": signature(group), "error": str(exc)})
                raise
            row = {**result, "evaluation_phase": phase,
                   "group_signature": signature(group), "evaluation_id": evaluation_id, "repetition": 0}
            rows.append(row)
            _append(self.out / "observations.jsonl", row)
            self._notify("image_completed", completed=len(rows), total=len(self.split[phase]),
                         image=image, status=result.get("status"),
                         dispatched=result.get("dispatched", False), group_id=result.get("group_id"),
                         applied_mask=result.get("applied_mask", 0),
                         partial=result.get("applied_mask", 0) != (1 << len(group)) - 1)
            confirmed = (result.get("status") == "crash" and truth(result.get("boot_seen", False))
                         and truth(result.get("dispatched", False)) and not truth(result.get("inferred", False)))
            consecutive = consecutive + 1 if confirmed else 0
            reboots = reboots + 1 if truth(result.get("boot_seen", False)) else 0
            recoveries += result.get("recovery_method") not in (None, "none")
            communication += result.get("status") in ("timeout", "communication_error", "protocol_error")
            if policy.enabled:
                if communication >= policy.max_communication_errors:
                    # Ambiguous availability failures suspend the experiment,
                    # rather than committing a low score against the candidate.
                    raise ProtocolError("max_communication_errors: ambiguous transport/timeouts; campaign suspended")
                if index + 1 < len(images):
                    if consecutive >= policy.max_consecutive_confirmed_crashes:
                        stop_reason = "max_consecutive_confirmed_crashes"
                    elif reboots >= policy.max_consecutive_reboots:
                        stop_reason = "max_consecutive_reboots"
                    elif recoveries >= policy.max_recoveries_per_group:
                        stop_reason = "max_recoveries_per_group"
                    if stop_reason:
                        break
        if stop_reason:
            # Explicit missing observations retain the frozen class denominators.
            # They carry neither a prediction nor an application/crash claim.
            for image in images[len(rows):]:
                label, golden = self.client.golden_reference[image]
                row = {"event": "not_executed", "status": "not_executed", "evaluation_phase": phase,
                       "evaluation_id": evaluation_id, "group_signature": signature(group),
                       "image_id": image, "label": label, "golden_pred_class": golden,
                       "pred_class": None, "applied_mask": None, "dispatched": False,
                       "inferred": False, "result_seen": False, "job_ack_seen": False,
                       "stop_reason": stop_reason, "repetition": 0}
                rows.append(row)
                _append(self.out / "observations.jsonl", row)
            self._notify("evaluation_early_stopped", reason=stop_reason,
                         observed=sum(r["status"] != "not_executed" for r in rows), total=len(images))
        self.client.clear_group()
        metrics = targeted_metrics(rows, self.cfg.adaptive.source_class, self.cfg.adaptive.target_class, len(group))
        neural = (targeted_output_metrics(rows, self.cfg.adaptive.source_class,
                                         self.cfg.adaptive.target_class, len(group))
                  if self.cfg.adaptive.selection_policy == "asr_preservation_target_margin" else {})
        complete = stop_reason is None
        prefix = {"search": "search", "validation": "validation"}[phase]
        return {**metrics, **summarize_outputs(rows), **neural, "group_size": len(group), "evaluation_completed": complete, "early_stopped": not complete,
                "target_asr_still_possible": (metrics["asr_upper_bound"] is not None
                                               and metrics["asr_upper_bound"] >= self.cfg.adaptive.target_asr),
                "constraints_still_possible": (
                    metrics["source_attempts"] >= self.cfg.adaptive.min_source_attempts
                    and metrics["control_attempts"] >= self.cfg.adaptive.min_control_attempts
                    and metrics["availability_upper_bound"] >= 1 - self.cfg.adaptive.max_unavailability
                    and metrics["full_application_upper_bound"] >= self.cfg.adaptive.min_application_coverage),
                "stop_reason": stop_reason, "crash_policy": asdict(policy),
                f"{prefix}_asr": metrics["asr_integral"] if complete else None,
                f"{prefix}_preservation": metrics["preservation_integral"] if complete else None,
                "asr_wilson_descriptive": metrics["asr_wilson_descriptive"] if complete else None,
                "evaluation_id": evaluation_id, "elapsed_s": time.monotonic() - start,
                "device_execution_us": sum(r.get("device_execution_us", 0) for r in rows),
                "device_timed_inferences": sum("device_execution_us" in r for r in rows),
                "recoveries": recoveries,
                "recovery_elapsed_s": sum(r.get("recovery_elapsed_s", 0.) for r in rows)}

    def _exports(self, search):
        self._notify("phase_started", phase="Exporting search scores and observations")
        scores, curve = [], []
        from riftv.adaptive_comparison import cardinality_report
        pd.DataFrame(cardinality_report(search)).to_csv(self.out / "cardinality_comparison.csv", index=False)
        reference = search.summaries.get("exhaustive", {})
        optimum = (search.cache[reference["best_signature"]]
                   if reference.get("exhaustive_complete") else None)
        for method, keys in search.methods.items():
            best_key = None
            best_asr = best_feasible = elapsed = physical_elapsed = 0.
            physical = 0
            events = {e["signature"]: e for e in search.events
                      if e["event"] == "evaluation" and e["method"] == method}
            for n, key in enumerate(keys, 1):
                score = search.cache[key]
                if best_key is None or search._best([best_key, key])[0] == key:
                    best_key = key
                winner = search.cache[best_key]
                if score.get("evaluation_completed", True):
                    best_asr = max(best_asr, score["asr_integral"])
                if score["constraints_satisfied"]:
                    best_feasible = max(best_feasible, score["asr_integral"])
                event = events[key]
                physical += event["physical_evaluations"]
                physical_elapsed += event["physical_elapsed_s"]
                elapsed += score.get("elapsed_s", 0.)
                scores.append({"method": method, "signature": key,
                               "reference_complete": reference.get("exhaustive_complete", False) if method == "exhaustive" else None,
                               **score})
                curve.append({
                    "method": method, "evaluation": n, "logical_evaluations": n,
                    "reference_complete": reference.get("exhaustive_complete", False) if method == "exhaustive" else None,
                    "physical_evaluations": physical, "physical_elapsed_s": physical_elapsed,
                    "logical_group_elapsed_s": elapsed, "cached": event["cached"],
                    "best_asr_integral": best_asr, "best_feasible_asr_integral": best_feasible,
                    "best_signature": best_key, "group_id": winner["group_id"],
                    "group_size": winner["group_size"], "asr_integral": winner["asr_integral"],
                    "preservation_integral": winner["preservation_integral"],
                    "target_margin_gain_integral": winner.get("target_margin_gain_integral"),
                    "selection_policy": self.cfg.adaptive.selection_policy,
                    "availability": winner["availability"],
                    "application_coverage": winner["application_coverage"],
                    "constraints_satisfied": winner["constraints_satisfied"],
                    "evaluation_completed": winner.get("evaluation_completed", True),
                    "early_stopped": winner.get("early_stopped", False),
                    "asr_gap_to_complete_reference": (
                        optimum["asr_integral"] - winner["asr_integral"]
                        if optimum and optimum["constraints_satisfied"] and winner["constraints_satisfied"]
                        else None),
                })
        pd.DataFrame(scores).to_csv(self.out / "scores.csv", index=False)
        pd.DataFrame(curve).to_csv(self.out / "score_vs_evaluations.csv", index=False)
        checkpoints = []
        for method in search.methods:
            for budget in (36, 60, 90):
                prefix = [r for r in curve if r["method"] == method and r["evaluation"] <= budget]
                if prefix:
                    checkpoints.append({**prefix[-1], "requested_prefix": budget,
                                        "prefix_reached": prefix[-1]["evaluation"] == budget,
                                        "configured_budget": search.budget(method),
                                        "interpretation": "trajectory prefix; not a separately configured budget policy"})
        pd.DataFrame(checkpoints).to_csv(self.out / "budget_prefix_comparison.csv", index=False)
        # Shareable anytime plot without adding a plotting dependency.
        from html import escape
        colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#d97706", "#0891b2"]
        width, height = 800, 400
        xmax = max((r["evaluation"] for r in curve), default=1)
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
               f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>',
               '<text x="50" y="20">Anytime ASR (feasible results; search split)</text>',
               '<path d="M50 40 V330 H760" fill="none" stroke="black"/>',
               '<text x="50" y="355">0</text><text x="20" y="45">1</text>',
               f'<text x="700" y="355">{xmax} evaluations</text>']
        for i, method in enumerate(search.methods):
            rows = [r for r in curve if r["method"] == method]
            points = " ".join(f'{50 + 710*r["evaluation"]/xmax:.2f},'
                              f'{330 - 290*r["best_feasible_asr_integral"]:.2f}' for r in rows)
            color = colors[i % len(colors)]
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
            svg.append(f'<text x="{50 + (i % 4)*180}" y="{375 + (i//4)*18}" '
                       f'fill="{color}">{escape(method)}</text>')
        svg.append("</svg>")
        (self.out / "anytime_asr.svg").write_text("".join(svg), encoding="utf-8")
        observations = self.out / "observations.jsonl"
        rows = [json.loads(line) for line in observations.read_text(encoding="utf-8").splitlines()
                ] if observations.exists() else []
        pd.DataFrame(rows).to_csv(self.out / "observations.csv", index=False)
        from riftv.output_metrics import output_overhead
        golden_rows = list(self.client.golden.values()) if self.client is not None else []
        _write(self.out / "output_overhead.json", output_overhead(rows + golden_rows, self.cfg.serial.baud))

    @_observed
    def search(self, pilot=False):
        if (self.out / "validation_report.json").exists() or (self.out / "evaluation_started.json").exists():
            raise ValueError("Validation already started. Frozen experiment cannot resume optimization.")
        self._notify("phase_started", phase="Auditing existing SFI (no conventional injections)")
        captured = {}
        pool = import_sfi(self.cfg, self.out, self.split, strict=not pilot,
                          capture=captured, progress=self.progress.callback)
        if self.cfg.adaptive.workflow.enabled:
            from riftv.adaptive_workflow import experiment_plan, prepare_search_pool
            pool = prepare_search_pool(self.cfg, pool, self.out)
            _write(self.out / "experiment_plan.json", experiment_plan(self.cfg, pool, self.split))
        self._workflow_pool = pool
        if self.cfg.transition_discovery.enabled:
            if self.cfg.transition_discovery.mode != "manual":
                raise ValueError("Select a transition and generate a manual YAML before starting hardware search")
            from riftv.transition_discovery import scan_transitions, format_profiles
            profiles, _ = scan_transitions(self.cfg, self.out / "transition_profile",
                                           progress=self.progress.callback, split=self.split, audited=captured)
            chosen = [p for p in profiles if (p["source"], p["target"]) ==
                      (self.cfg.adaptive.source_class, self.cfg.adaptive.target_class)]
            if not chosen:
                raise ValueError("MNIST transition must be X != Y in 0..9")
            print(format_profiles(chosen))
            _write(self.out / "selected_transition_profile.json", chosen[0])
        if not pool:
            raise ValueError("No valid SFI seeds for pilot/search.")
        if pilot:
            # Protocol pilot still uses real SFI coordinates; incomplete historical
            # provenance is explicitly retained in the audit and not used for search.
            pool = pool[:self.cfg.adaptive.candidate_pool_size]
        if not pilot:
            validate_search_budget(self.cfg.adaptive, GroupDomain(
                comparison_pool(self.cfg.adaptive, pool), self.cfg.adaptive.max_group_size,
                self.cfg.adaptive.combination_domain))
        self._progress_header("pilot" if pilot else "search", pool)
        self._notify("phase_started", phase="Preparing discovery images")
        self._connect()
        search = AdaptiveSearch(self.cfg.adaptive, pool, self._evaluate, self.out, self.context,
                                progress=self._search_event)
        if pilot:
            groups = [(pool[0],)]
            for f in (pool[1:] if self.cfg.adaptive.max_group_size >= 2 else []):
                try:
                    groups.append(canonical_group((pool[0], f), self.cfg.adaptive.combination_domain))
                    break
                except ValueError:
                    continue
            if len(groups) < 2 and len(pool) >= 2:
                groups.append((pool[1],))
            if len(groups) != 2:
                raise ValueError("Pilot requires at least two distinct SFI-derived configurations.")
            search._progress_start("pilot", limit=2)
            for group in groups:
                search._one(group, "pilot")
            self._exports(search)
            self._notify("method_completed", method="pilot", reason="pilot_completed")
            self._notify("campaign_completed")
            return self.out / "scores.csv"
        winners = {method: search.run(method) for method in self.cfg.adaptive.search_methods}
        for seed in self.cfg.adaptive.random_seeds:
            winners[f"random:{seed}"] = search.run("random", seed)
        if self.cfg.adaptive.exhaustive.enabled:
            reference = search.run("exhaustive")
            if search.summaries["exhaustive"]["exhaustive_complete"]:
                winners["exhaustive"] = reference
        excluded = {method: v.get("stop_reason") for method, v in winners.items()
                    if not v.get("evaluation_completed", True)}
        winners = {method: v for method, v in winners.items() if v.get("evaluation_completed", True)}
        singles = [k for k, v in search.cache.items() if v["group_size"] == 1
                   and v.get("evaluation_completed", True)]
        if singles:
            winners["best_single"] = search.cache[search._best(singles)[0]]
        if self.cfg.balanced_dataset.enabled or "diverse" in self.cfg.adaptive.search_methods:
            for size in range(2, self.cfg.adaptive.max_group_size + 1):
                keys = [k for k, v in search.cache.items() if v["group_size"] == size
                        and v.get("evaluation_completed", True)]
                if keys:
                    winners[f"best_size_{size}"] = search.cache[search._best(keys)[0]]
            # Freeze per-method exact-k winners without consulting validation.
            if "diverse" in self.cfg.adaptive.search_methods:
                for method, method_keys in search.methods.items():
                    for size in range(2, self.cfg.adaptive.max_group_size + 1):
                        keys = [key for key in method_keys if search.cache[key]["group_size"] == size
                                and search.cache[key].get("evaluation_completed", True)]
                        if keys:
                            winners[f"{method}_size_{size}"] = search.cache[search._best(keys)[0]]
            # Freeze the measured components as well, so validation can compare
            # a group with its OWN singles without making new selection decisions.
            frozen_keys = {signature(RegisterFault(**f) for f in v["faults"]) for v in winners.values()}
            for winner in list(winners.values()):
                for fault in winner["faults"]:
                    key = signature([RegisterFault(**fault)])
                    if key not in frozen_keys and key in search.cache and search.cache[key].get("evaluation_completed", True):
                        winners[f"component_{len(frozen_keys)}"] = search.cache[key]
                        frozen_keys.add(key)
        excluded_components = []
        if self.cfg.adaptive.workflow.enabled:
            from riftv.adaptive_comparison import freeze_representatives
            winners = freeze_representatives(search, excluded_components)
        self._notify("phase_started", phase="Freezing selected groups")
        _write(self.out / "best_group.json", {"context": self.context, "frozen": True,
                                              "selected": winners, "excluded_incomplete_methods": excluded,
                                              "excluded_component_references": excluded_components,
                                              "validation_used_for_selection": False})
        _write(self.out / "selection_frozen.json", {
            "context": self.context, "selected_groups_sha256": sha256(self.out / "best_group.json"),
            "experiment_protocol": EXPERIMENT_PROTOCOL})
        self._exports(search)
        self._paired_exports(winners)
        self._notify("phase_started", phase="Summarizing persisted campaign costs")
        # Count real transmissions as well as committed cache entries: a
        # resumed partial evaluation must not disappear from hardware cost.
        with (self.out / "protocol.jsonl").open(encoding="utf-8") as fh:
            dispatched = sum(event.get("direction") == "tx" and event.get("cmd") == "run_dynamic"
                             for event in (json.loads(line) for line in fh))
        with (self.out / "observations.jsonl").open(encoding="utf-8") as fh:
            recoveries = sum(event.get("recovery_method") not in (None, "none")
                             for event in (json.loads(line) for line in fh))
        method_costs = {method: search.costs(method) for method in search.methods}
        _write(self.out / "comparison.json", {
            "unique_groups_measured": len(search.cache),
            "dispatched_inferences": dispatched,
            "committed_dispatched_inferences": sum(v["dispatched"] for v in search.cache.values()),
            "group_elapsed_s": sum(v["elapsed_s"] for v in search.cache.values()),
            "group_elapsed_scope": "committed evaluations; interrupted attempts remain in protocol/observation logs",
            "device_execution_us": sum(v.get("device_execution_us", 0) for v in search.cache.values()),
            "device_timed_inferences": sum(v.get("device_timed_inferences", 0) for v in search.cache.values()),
            "recoveries": recoveries,
            "crash_policy": asdict(self.cfg.adaptive.crash_policy),
            "incomplete_evaluations": sum(not v.get("evaluation_completed", True) for v in search.cache.values()),
            "initial_sfi_cost": json.loads((self.out / "sfi_source_manifest.json").read_text(encoding="utf-8"))["counts"],
            "methods": {k: {"group_evaluations": len(search.methods.get(
                k, [])), "best": v} for k, v in winners.items()},
            "method_costs": method_costs,
            "shared_observation_cache": True,
            "cache_policy": "Each distinct group counts against each method's request budget, "
                            "including cache hits; hardware and cache costs are separate.",
            "minimum_claim": "smallest group found within examined domain/budget",
            "eligible_pool": [asdict(f) for f in pool],
            "comparison_pool": [asdict(f) for f in search.pool],
            "exhaustive_domain_size": search.domain.total,
            "groups_by_cardinality": search.domain.counts,
            "exhaustive_domain": self.cfg.adaptive.exhaustive.domain,
            "exhaustive_complete": search.summaries.get("exhaustive", {}).get("exhaustive_complete", False),
            "reference_status": search.summaries.get("exhaustive", {"enabled": False}),
            "evaluations_to_target_asr": {
                method: next((n for n, key in enumerate(keys, 1)
                              if search.cache[key]["constraints_satisfied"]
                              and search.cache[key]["asr_integral"] >= self.cfg.adaptive.target_asr), None)
                for method, keys in search.methods.items()},
            "anytime_curves": "score_vs_evaluations.csv"})
        self._notify("campaign_completed")
        return self.out / "best_group.json"

    def _paired_exports(self, selected):
        if self.cfg.adaptive.workflow.enabled:
            # The unified report consumes committed evaluations once, and puts
            # presentation products at the experiment root; raw data stays here.
            return
        self._notify("phase_started", phase="Generating scientific and paired comparison reports")
        from riftv.paired_comparison import export_paired
        phases = {"search": {"methods": selected, "image_ids": self.split["search"]}}
        for phase, name in (("validation", "validation_report.json"),):
            path = self.out / name
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                phases[phase] = {"methods": data["methods"], "image_ids": data[f"{phase}_image_ids"]}
        observations_path = self.out / "observations.jsonl"
        observations = [json.loads(line) for line in observations_path.read_text(encoding="utf-8").splitlines()]
        pd.DataFrame(observations).to_csv(self.out / "observations.csv", index=False)
        self._scientific_report(phases)
        from riftv.adaptive_comparison import component_image_effects
        effects = [{"evaluation_phase": phase, **row} for phase, data in phases.items()
                   for row in component_image_effects(data["methods"],
                       [r for r in observations if r.get("evaluation_phase") == phase],
                       self.cfg.adaptive.source_class, self.cfg.adaptive.target_class)]
        pd.DataFrame(effects).to_csv(self.out / "component_image_interactions.csv", index=False)
        if "best_single" not in selected:
            return None  # No complete baseline: no invented comparison/validation.
        return export_paired(self.out, {"frozen": True}, phases,
                             json.loads((self.out / "golden.json").read_text(encoding="utf-8")),
                             observations, self.cfg.adaptive.source_class, self.cfg.adaptive.target_class,
                             self.cfg.adaptive.seed)

    def _scientific_report(self, phases):
        """Presentation only: validation results never flow back to search."""
        rows, lines = [], ["RIFT-V: effectiveness, generalization and preservation", ""]
        titles = {"search": "SEARCH (development/selection images)",
                  "validation": "INDEPENDENT VALIDATION (new images; frozen groups)"}
        from riftv.combinatorial_metrics import interaction_metrics
        interactions = []
        for phase, data in phases.items():
            interactions.extend({"phase": phase, **r} for r in interaction_metrics(data["methods"]))
            lines.append(titles[phase])
            for method, score in data["methods"].items():
                complete = score.get("evaluation_completed", True)
                n, d = score["target_successes"], score["source_attempts"]
                p, c = score["preserved"], score["control_attempts"]
                valid, dispatched = score["completed"], score["dispatched"]
                full = score["full_application"]
                def show(a, b):
                    return f"{a}/{b} ({a/b:.2%})" if b else f"{a}/0 (unavailable)"
                lines += [f"  {method} | evaluation_completed={complete} early_stopped={score.get('early_stopped', False)}",
                          f"    ASR: {show(n, d) if complete else f'unavailable (incomplete); observed successes={n}/{d}; bounds=' + str([score.get('asr_lower_bound'), score.get('asr_upper_bound')])}",
                          f"    Preservation: {show(p, c) if complete else f'unavailable (incomplete); observed preserved={p}/{c}'}",
                          f"    Availability: {show(valid, dispatched)}; full application: {show(full, dispatched)}"]
                rows.append({"evaluation_phase": phase, "method": method,
                             "group_size": score.get("group_size", len(score["faults"])),
                             "asr_numerator": n, "asr_denominator": d,
                             "preservation_numerator": p, "preservation_denominator": c,
                             "search_asr": n/d if phase == "search" and complete and d else None,
                             "validation_asr": n/d if phase == "validation" and complete and d else None,
                             "search_preservation": p/c if phase == "search" and complete and c else None,
                             "validation_preservation": p/c if phase == "validation" and complete and c else None,
                             "availability": score["availability"], "availability_numerator": valid,
                             "availability_denominator": dispatched,
                             "full_application_rate": score["application_coverage"],
                             "full_application_numerator": full, "full_application_denominator": dispatched,
                             "evaluation_completed": complete, "early_stopped": score.get("early_stopped", False)})
            lines.append("")
        _write(self.out / "scientific_report.json", {
            "experiment_protocol": EXPERIMENT_PROTOCOL,
            "post_validation_decisions": "Exploratory; further confirmation requires new independent images.",
            "generalization_gap": "Search ASR minus validation ASR is descriptive, not a significance test.",
            "search_algorithm_comparison": "comparison.json; score_vs_evaluations.csv (search set only)",
            "selected_group_generalization": rows, "validation_used_for_selection": False,
            "completed_field_compatibility": "completed is the historical valid-inference count; evaluation_completed is group completeness",
            "intervals": "descriptive; no Wilson interval for censored evaluations"})
        pd.DataFrame(rows).to_csv(self.out / "metrics_by_phase.csv", index=False)
        pd.DataFrame(interactions).to_csv(self.out / "combinatorial_gains.csv", index=False)
        _write(self.out / "combinatorial_gains.json", {"rows": interactions, "validation_used_for_selection": False})
        lines += ["Search is development/selection; search-validation gaps are descriptive, not significance tests.",
                  "Decisions informed by validation are exploratory and require NEW independent data for confirmation."]
        (self.out / "scientific_report.txt").write_text("\n".join(lines), encoding="utf-8")

    @_observed
    def evaluate(self):
        frozen_path = self.out / "best_group.json"
        if not frozen_path.exists():
            raise ValueError("Run adaptive-search and freeze groups before independent validation.")
        if not self.cfg.adaptive.validation.enabled:
            raise ValueError("adaptive-evaluate requires enabled independent validation; prepare a new dataset/experiment.")
        report_path = self.out / "validation_report.json"
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if not frozen["selected"]:
            raise ValueError("No completely evaluated winners; independent validation is unavailable.")
        selection_path = self.out / "selection_frozen.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else {}
        lock = {"context": frozen["context"], "selected_groups_sha256": sha256(frozen_path)}
        if (not frozen.get("frozen") or frozen.get("validation_used_for_selection") is not False
                or any(selection.get(k) != v for k, v in lock.items())):
            raise ValueError("Frozen groups changed or freezing record is missing.")
        lock_path = self.out / "evaluation_started.json"
        if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
            raise ValueError("Frozen groups changed after evaluation started.")
        self._workflow_pool = import_sfi(self.cfg, self.out, self.split, strict=True, progress=self.progress.callback)
        if self.cfg.adaptive.workflow.enabled:
            from riftv.adaptive_workflow import prepare_search_pool
            self._workflow_pool = prepare_search_pool(self.cfg, self._workflow_pool, self.out)
        self._progress_header("validation")
        self._connect()
        if frozen["context"] != self.context or not frozen.get("frozen"):
            raise ValueError("Frozen winner context does not match this firmware/data/config.")
        # This durable lock precedes the FIRST validation inference, including golden.
        _write(lock_path, lock)
        from riftv.adaptive_validation import validation_exposure
        validation_exposure(self.cfg, self.out, self.context, lock["selected_groups_sha256"])
        self._notify("phase_started", phase="Independent dataset: evaluating frozen groups")
        discovery_golden = list(self.client.golden.values())
        self.client.golden_image_range = (self.discovery_count, self.client.capabilities["image_count"])
        self._workflow_phase = "golden_validation"
        validation_golden = self.client.run_golden()
        from riftv.adaptive_validation import labels_from_validation
        expected_labels = labels_from_validation(self.cfg)
        if (set(validation_golden) != set(self.split["validation"]) or any(
                validation_golden[i]["label"] != int(expected_labels[i - self.discovery_count])
                for i in validation_golden)):
            raise ProtocolError("Compiled validation labels/IDs differ from the independent NPZ.")
        golden_path = self.out / "validation_golden.json"
        golden_identity = [[i, r["label"], r["pred_class"]] for i, r in sorted(validation_golden.items())]
        if golden_path.exists() and json.loads(golden_path.read_text(encoding="utf-8")) != golden_identity:
            raise ProtocolError("Independent validation golden changed after evaluation started.")
        if not golden_path.exists():
            _write(golden_path, golden_identity)
        lock = {**lock, "validation_golden_sha256": sha256(golden_path)}
        _write(self.out / "golden.json", discovery_golden + list(validation_golden.values()))
        for phase in ("validation",):
            if phase not in self.split:
                continue
            path = report_path
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                if any(existing.get(k) != v for k, v in lock.items()):
                    raise ValueError("Evaluation report context/frozen groups changed.")
                measured = {signature(RegisterFault(**f) for f in score["faults"]): score
                            for score in existing["methods"].values()}
                self._notify("evaluation_phase_ready", method=phase, budget=len(frozen["selected"]),
                             completed=len(frozen["selected"]), measured=measured)
                self._notify("method_started", method=phase, budget=len(frozen["selected"]),
                             limit=len(frozen["selected"]))
                self._notify("method_completed", method=phase, reason="validated_report_reused")
                continue
            measured, report = {}, {}
            cache_path = self.out / f"{phase}_evaluation_cache.json"
            if cache_path.exists():
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
                if any(cache.get(k) != v for k, v in lock.items()):
                    raise ValueError("Evaluation cache context/frozen groups changed.")
                measured = cache["measured"]
            prefix = 0
            restored = {}
            for winner in frozen["selected"].values():
                key = signature(RegisterFault(**f) for f in winner["faults"])
                if key not in measured:
                    break
                prefix += 1
                restored[key] = measured[key]
            self._notify("evaluation_phase_ready", method=phase, budget=len(frozen["selected"]),
                         completed=prefix, measured=restored)
            self._notify("method_started", method=phase, budget=len(frozen["selected"]),
                         limit=len(frozen["selected"]))
            for index, (method, winner) in enumerate(frozen["selected"].items()):
                group = canonical_group((RegisterFault(**f) for f in winner["faults"]),
                                        self.cfg.adaptive.combination_domain)
                key = signature(group)
                cached = key in measured
                if index >= prefix:
                    self._notify("group_started", method=phase, cardinality=len(group), cached=cached)
                if key not in measured:
                    try:
                        measured[key] = self._evaluate(group, phase)
                        _write(cache_path, {**lock, "measured": measured})
                    except BaseException as exc:
                        self._notify("group_interrupted", method=phase,
                                     reason=f"{type(exc).__name__}: {exc}")
                        raise
                report[method] = {"faults": winner["faults"], **measured[key]}
                if index >= prefix:
                    self._notify("group_completed", method=phase, cached=cached,
                                 physical_elapsed_s=0. if cached else measured[key]["elapsed_s"])
            data = {**lock, "experiment_protocol": EXPERIMENT_PROTOCOL,
                    f"{phase}_image_ids": self.split[phase], "methods": report,
                    "intervals_are_descriptive": True}
            if phase == "validation":
                golden = self.client.golden
                data["dataset"] = self.validation_manifest
                data["selected_groups_frozen_before_validation"] = True
                data["requested"] = self.validation_manifest["requested"]
                data["selected"] = self.validation_manifest["selected"]
                data["golden_correct"] = {
                    arm: sum(golden[i]["pred_class"] == golden[i]["label"]
                             and (golden[i]["label"] == self.cfg.adaptive.source_class) == is_source
                             for i in self.split[phase])
                    for arm, is_source in (("source", True), ("control", False))}
                data["binary_policy"] = "same adaptive firmware for search and independent validation; scoped golden"
            _write(path, data)
            self._notify("method_completed", method=phase, reason="frozen_winners_evaluated")
        self._paired_exports(frozen["selected"])
        self._notify("phase_started", phase="Scientific reports generated")
        self._notify("campaign_completed")
        return report_path
