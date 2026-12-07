"""Experiment lifecycle: prepare → build → flash → run → analyze."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Union

from riftv.config import ExperimentConfig, load_config
from riftv.population import (
    CampaignArtifacts,
    ModelIntrospector,
    prepare_memory_campaign,
    prepare_register_campaign,
)
from riftv.headers import install_headers, write_headers
from riftv import builder as pio_builder
from riftv.uart import capture as uart_capture
from riftv.classify import classify_results
from riftv.analysis import generate_physical_report, PhysicalAnalysisReport
from riftv.overhead import OverheadReport, load_overhead_report
from riftv.model_utils import (
    quantize_model as _quantize_model,
    prepare_test_subset as _prepare_test_subset,
)


class Experiment:
    """High-level orchestrator for a fault-injection experiment.

    Usage::

        from riftv import Experiment, load_config

        cfg = load_config("configs/memoryfi.yaml")
        exp = Experiment(cfg)

        exp.prepare()       # generate population, sample, headers
        exp.build()         # pio build
        exp.flash()         # pio upload
        exp.run()           # UART capture
        exp.analyze()       # classify results

        # Or run the full pipeline:
        exp.execute()
    """

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.out_dir: Path = cfg.resolve_output_dir()
        self.artifacts: Optional[CampaignArtifacts] = None
        self._reg_artifacts: Optional[CampaignArtifacts] = None
        self._mem_artifacts: Optional[CampaignArtifacts] = None
        self._introspector: Optional[ModelIntrospector] = None

    # ------------------------------------------------------------------ #
    # Step 0a: QUANTIZE — convert Keras model to int8 TFLite
    # ------------------------------------------------------------------ #

    def quantize_model(
        self,
        model_path: str | Path,
        output_path: Optional[str | Path] = None,
        representative_data: Optional["np.ndarray"] = None,
        dataset_name: Optional[str] = None,
        calibration_data_path: Optional[str | Path] = None,
        num_calibration_samples: int = 500,
        preprocess_fn=None,
    ) -> Path:
        """Quantize a Keras model to int8 TFLite and save it.

        The resulting ``.tflite`` is placed at *output_path* (defaults to the
        path declared in ``model.tflite`` in the config), ready to be used by
        ``prepare()``.

        Parameters
        ----------
        model_path:
            ``.h5`` / ``.keras`` file or SavedModel directory.
        output_path:
            Where to write the ``.tflite`` file.  Defaults to
            ``cfg.model.tflite``.
        representative_data:
            NumPy array for calibration.  When *None* and *dataset_name* is
            provided, the training split is loaded automatically.
        dataset_name:
            ``"mnist"``, ``"fashion_mnist"``, ``"cifar10"``, or
            ``"cifar100"``.  Used for auto-loading calibration data.
        calibration_data_path:
            Path to a ``.npz`` file with calibration images.  Must contain
            one of these key pairs: ``(images, labels)``,
            ``(x_test, y_test)``, or ``(x, y)``.  Takes priority over
            *dataset_name* when *representative_data* is not provided.
        num_calibration_samples:
            How many samples to use for calibration (default 500).
        preprocess_fn:
            Optional callable ``(np.ndarray) -> np.ndarray`` applied to
            calibration data.  Must match training preprocessing.  When
            *None*, divides by 255 if data looks like uint8.

        Returns
        -------
        Path
            The written ``.tflite`` file.
        """
        if output_path is None:
            output_path = self.cfg.tflite_path
        result = _quantize_model(
            model_path=model_path,
            output_path=output_path,
            representative_data=representative_data,
            dataset_name=dataset_name,
            calibration_data_path=calibration_data_path,
            num_calibration_samples=num_calibration_samples,
            preprocess_fn=preprocess_fn,
        )
        print(
            f"[experiment] Quantized model ready at {result}",
            file=sys.stderr,
        )
        return result

    # ------------------------------------------------------------------ #
    # Step 0b: SUBSET — build random test-subset .npz
    # ------------------------------------------------------------------ #

    def prepare_test_subset(
        self,
        subset_size: int = 100,
        output_path: Optional[str | Path] = None,
        x: Optional["np.ndarray"] = None,
        y: Optional["np.ndarray"] = None,
        dataset_name: Optional[str] = None,
        test_data_path: Optional[Union[str, Path]] = None,
        seed: int = 42,
        preprocess_fn=None,
    ) -> Path:
        """Create a random test-subset ``.npz`` for the firmware.

        The file is saved at *output_path* (defaults to ``model.subset_npz``
        in the config) with the keys ``images``, ``labels``, and
        ``test_indices`` expected by the header generator.

        Parameters
        ----------
        subset_size:
            Number of test samples to draw (default 100).
        output_path:
            Destination ``.npz`` file.  Defaults to ``cfg.model.subset_npz``.
        x, y:
            Full test images and labels.  If omitted, *test_data_path* or
            *dataset_name* is used.
        dataset_name:
            ``"mnist"``, ``"fashion_mnist"``, ``"cifar10"``, or
            ``"cifar100"``.  The test split is loaded automatically.
        test_data_path:
            Path to an ``.npz`` file with the full test set.  Must contain
            one of these key pairs: ``(images, labels)``,
            ``(x_test, y_test)``, or ``(x, y)``.
        seed:
            Random seed for reproducibility.
        preprocess_fn:
            Optional callable ``(np.ndarray) -> np.ndarray`` applied to
            the image batch.  Must match training preprocessing.  When
            *None*, divides by 255 if data looks like uint8.

        Returns
        -------
        Path
            The written ``.npz`` file.
        """
        user_supplied_path = output_path is not None
        configured_path = self.cfg.subset_npz_path
        if not user_supplied_path:
            # Derive a filename that reflects the actual parameters used,
            # placed next to the path configured in the YAML so that
            # downstream steps (which read cfg.subset_npz_path) keep working.
            if dataset_name is not None:
                stem = f"{dataset_name}_{subset_size}_subset"
            elif test_data_path is not None:
                stem = f"{Path(test_data_path).stem}_{subset_size}_subset"
            else:
                stem = f"subset_{subset_size}"
            output_path = configured_path.with_name(f"{stem}.npz")

        result = _prepare_test_subset(
            output_path=output_path,
            subset_size=subset_size,
            x=x,
            y=y,
            dataset_name=dataset_name,
            test_data_path=test_data_path,
            seed=seed,
            preprocess_fn=preprocess_fn,
        )

        # Keep cfg.subset_npz_path in sync with the file we just wrote so
        # that prepare()/run() pick up the right .npz instead of the stale
        # name baked into the YAML.
        if Path(result).resolve() != configured_path.resolve():
            try:
                rel = Path(result).resolve().relative_to(self.cfg._root)
                self.cfg.model.subset_npz = str(rel).replace("\\", "/")
            except ValueError:
                self.cfg.model.subset_npz = str(Path(result).resolve())
            print(
                f"[experiment] cfg.model.subset_npz updated → {self.cfg.model.subset_npz}",
                file=sys.stderr,
            )

        print(
            f"[experiment] Test subset ready at {result}",
            file=sys.stderr,
        )
        return result

    # ------------------------------------------------------------------ #
    # Step 1: PREPARE — population + sampling + header generation
    # ------------------------------------------------------------------ #

    def prepare(self) -> CampaignArtifacts:
        """Generate population, sample, write headers, install into firmware."""
        if self.cfg.balanced_dataset.enabled and not self.cfg.adaptive.workflow.enabled:
            if any((self.out_dir / name).exists() for name in ("results.jsonl", "sfi_checkpoint.json")):
                raise ValueError("Balanced SFI already started; resume with --step run, preserve existing preparation")
            from riftv.balanced_dataset import prepare_balanced
            from riftv.sfi_plan import campaign_plan
            prepare_balanced(self.cfg)
            campaign_plan(self.cfg, self.out_dir, enforce=True)
        print(f"[experiment] Preparing campaign '{self.cfg.campaign.type}' → {self.out_dir}", file=sys.stderr)

        self._introspector = ModelIntrospector(self.cfg.tflite_path)
        model_op_names = [op.op_name for op in self._introspector.collect_operators()]
        ctype = self.cfg.campaign.type
        compiled_subset = self.cfg.subset_npz_path
        validation_manifest = None
        if self.cfg.adaptive.enabled:
            from riftv.adaptive_validation import compiled_dataset
            compiled_subset, validation_manifest = compiled_dataset(self.cfg, self.out_dir)

        if ctype == "register":
            self.artifacts = prepare_register_campaign(
                self._introspector, self.cfg.campaign, self.cfg.sampling, self.out_dir,
            )
            trainable_csv = self.out_dir / "trainable_operator_instances.csv"
            mi = self.artifacts.multi_injection
            write_headers(
                "register",
                self.artifacts.headers_dir,
                self.cfg.tflite_path,
                compiled_subset,
                self.artifacts.selected_csv,
                trainable_ops_csv=trainable_csv,
                groups_csv=self.artifacts.groups_csv,
                multi_count=mi.count if mi and mi.enabled else 0,
                model_op_names=model_op_names,
            )

        elif ctype == "memory":
            self.artifacts = prepare_memory_campaign(
                self._introspector, self.cfg.campaign, self.cfg.sampling, self.out_dir,
            )
            tensor_records = list(self._introspector.collect_tensor_records().values())
            mi = self.artifacts.multi_injection
            write_headers(
                "memory",
                self.artifacts.headers_dir,
                self.cfg.tflite_path,
                self.cfg.subset_npz_path,
                self.artifacts.selected_csv,
                tensor_records=tensor_records,
                groups_csv=self.artifacts.groups_csv,
                multi_count=mi.count if mi and mi.enabled else 0,
                model_op_names=model_op_names,
            )

        elif ctype == "hybrid":
            # Run both campaigns into sub-directories
            reg_dir = self.out_dir / "register"
            mem_dir = self.out_dir / "memory"

            reg_artifacts = prepare_register_campaign(
                self._introspector, self.cfg.campaign, self.cfg.sampling, reg_dir,
            )
            trainable_csv = reg_dir / "trainable_operator_instances.csv"
            mi_reg = reg_artifacts.multi_injection
            write_headers(
                "register", reg_artifacts.headers_dir,
                self.cfg.tflite_path, self.cfg.subset_npz_path,
                reg_artifacts.selected_csv, trainable_ops_csv=trainable_csv,
                groups_csv=reg_artifacts.groups_csv,
                multi_count=mi_reg.count if mi_reg and mi_reg.enabled else 0,
                model_op_names=model_op_names,
            )

            mem_artifacts = prepare_memory_campaign(
                self._introspector, self.cfg.campaign, self.cfg.sampling, mem_dir,
            )
            tensor_records = list(self._introspector.collect_tensor_records().values())
            mi_mem = mem_artifacts.multi_injection
            write_headers(
                "memory", mem_artifacts.headers_dir,
                self.cfg.tflite_path, self.cfg.subset_npz_path,
                mem_artifacts.selected_csv, tensor_records=tensor_records,
                groups_csv=mem_artifacts.groups_csv,
                multi_count=mi_mem.count if mi_mem and mi_mem.enabled else 0,
                model_op_names=model_op_names,
            )

            self._reg_artifacts = reg_artifacts
            self._mem_artifacts = mem_artifacts
            # Use register as primary artifacts for header installation below
            self.artifacts = reg_artifacts
            print("[experiment] Hybrid: both register/ and memory/ artifacts generated.", file=sys.stderr)
        else:
            raise ValueError(f"Unknown campaign type: {ctype}")

        # Install headers into firmware
        installed = install_headers(
            self.artifacts.campaign_type,
            self.artifacts.headers_dir,
            self.cfg.firmware_src_path,
        )
        print(f"[experiment] Installed {len(installed)} headers → {self.cfg.firmware_src_path}", file=sys.stderr)

        from riftv.adaptive_sfi import sha256
        if self.cfg.adaptive.enabled:
            identity = ('#pragma once\n'
                        f'#define FI_MODEL_SHA256 "{sha256(self.cfg.tflite_path)}"\n'
                        f'#define FI_SUBSET_SHA256 "{sha256(self.cfg.subset_npz_path)}"\n'
                        f'#define FI_VALIDATION_SHA256 "{validation_manifest["subset_sha256"] if validation_manifest else ""}"\n')
            (self.artifacts.headers_dir / "adaptive_identity.h").write_text(identity, encoding="utf-8")
            (self.cfg.firmware_src_path / "adaptive_identity.h").write_text(identity, encoding="utf-8")

        # Write run manifest
        manifest = {
            "experiment": self.cfg.name,
            "campaign_type": ctype,
            "fault_duration": self.cfg.campaign.fault_duration,
            "output_dir": str(self.out_dir),
            "tflite": str(self.cfg.tflite_path),
            "subset_npz": str(self.cfg.subset_npz_path),
            "model_sha256": sha256(self.cfg.tflite_path),
            "subset_sha256": sha256(self.cfg.subset_npz_path),
            "adaptive_enabled": self.cfg.adaptive.enabled,
            "validation_dataset": validation_manifest,
            "multi_injection_enabled": bool(self.cfg.campaign.multi_injection and self.cfg.campaign.multi_injection.enabled),
            "sampling": {
                "confidence": self.cfg.sampling.confidence,
                "margin": self.cfg.sampling.margin,
                "p_prior": self.cfg.sampling.p_prior,
                "seed": self.cfg.sampling.seed,
            },
        }
        if self.cfg._config_path:
            snapshot = self.out_dir / "config.yaml"
            snapshot.write_bytes(self.cfg._config_path.read_bytes())
        else:
            from dataclasses import asdict
            snapshot = self.out_dir / "config.json"
            snapshot.write_text(json.dumps(asdict(self.cfg), default=str, indent=2), encoding="utf-8")
        manifest["config_snapshot"] = str(snapshot)
        manifest["config_sha256"] = sha256(snapshot)
        if self.artifacts and self.artifacts.selected_csv.exists():
            import pandas as pd
            manifest["selected_faults_sha256"] = sha256(self.artifacts.selected_csv)
            manifest["selected_faults_count"] = len(pd.read_csv(self.artifacts.selected_csv))
        from dataclasses import asdict
        manifest["resolved_config"] = json.loads(json.dumps(asdict(self.cfg), default=str))
        manifest_path = self.out_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[experiment] Manifest → {manifest_path}", file=sys.stderr)

        return self.artifacts

    # ------------------------------------------------------------------ #
    # Step 2: BUILD
    # ------------------------------------------------------------------ #

    def build(self, verbose: bool = False) -> None:
        """Build firmware for the configured campaign type."""
        if self.cfg.balanced_dataset.enabled:
            from riftv.sfi_plan import campaign_plan, verify_prepared
            campaign_plan(self.cfg, self.out_dir, enforce=True)
            verify_prepared(self.cfg, self.out_dir)
        if self.cfg.campaign.type == "hybrid":
            for ctype in ("register", "memory"):
                print(f"[experiment] Building firmware (env={ctype})...", file=sys.stderr)
                pio_builder.build(self.cfg, ctype, verbose=verbose)
            print("[experiment] Both builds succeeded.", file=sys.stderr)
            return
        ctype = self.cfg.campaign.type
        print(f"[experiment] Building firmware (env={ctype})...", file=sys.stderr)
        pio_builder.build(self.cfg, ctype, verbose=verbose)
        if self.cfg.balanced_dataset.enabled:
            from riftv.sfi_plan import check_binary_capacity
            check_binary_capacity(self.cfg)
        self._record_build()
        if self.cfg.balanced_dataset.enabled:
            from riftv.sfi_plan import verify_prepared
            path = self.out_dir / "run_manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["build_inputs_sha256"] = verify_prepared(self.cfg, self.out_dir)
            path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("[experiment] Build succeeded.", file=sys.stderr)

    def _record_build(self) -> None:
        """Persist actual artifacts, never synthesize hashes for historical runs."""
        from riftv.adaptive_sfi import sha256
        manifest_path = self.out_dir / "run_manifest.json"
        if not manifest_path.exists():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        build_dir = self.cfg.firmware_src_path.parent / ".pio" / "build" / pio_builder._pio_env_name(self.cfg.campaign.type)
        binary = build_dir / "firmware.bin"
        archived_binary = self.out_dir / "firmware.bin"
        has_results = any((self.out_dir / name).exists() for name in ("results.csv", "results.jsonl", "classified_results.csv"))
        if has_results and binary.exists() and (not archived_binary.exists() or sha256(binary) != sha256(archived_binary)):
            raise ValueError("Existing results cannot be attributed to this build. Use a new output directory for a new SFI campaign.")
        for name, key in (("firmware.bin", "firmware_sha256"), ("firmware.elf", "firmware_file_elf_sha256")):
            path = build_dir / name
            if path.exists():
                import shutil
                archived = self.out_dir / name
                shutil.copy2(path, archived)
                manifest[key] = sha256(archived)
                manifest[key + "_path"] = str(archived.resolve())
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ #
    # Step 3: FLASH
    # ------------------------------------------------------------------ #

    def flash(self, upload_port: Optional[str] = None, verbose: bool = False) -> None:
        """Flash firmware onto the target board."""
        if self.cfg.campaign.type == "hybrid":
            print("[experiment] Note: standalone flash with hybrid only flashes register.", file=sys.stderr)
            print("[experiment]       Use execute() for the full hybrid pipeline.", file=sys.stderr)
        ctype = self.cfg.campaign.type if self.cfg.campaign.type != "hybrid" else "register"
        if self.cfg.balanced_dataset.enabled:
            from riftv.sfi_plan import campaign_plan, check_binary_capacity, verify_prepared
            campaign_plan(self.cfg, self.out_dir, enforce=True)
            inputs = verify_prepared(self.cfg, self.out_dir)
            binary = check_binary_capacity(self.cfg)
            from riftv.adaptive_sfi import sha256
            manifest = json.loads((self.out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            if manifest.get("build_inputs_sha256") != inputs or manifest.get("firmware_sha256") != sha256(binary):
                raise ValueError("Balanced firmware build is absent/stale; build this prepared experiment before flash")
            # Identity must be archived/checked before overwriting the device.
            self._record_build()
        port = upload_port or self.cfg.serial.port
        print(f"[experiment] Flashing via {port} (env={ctype})...", file=sys.stderr)
        pio_builder.flash(self.cfg, ctype, upload_port=port, verbose=verbose)
        self._record_build()
        manifest_path = self.out_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["flashed_port"] = port
            manifest["flash_completed_utc"] = datetime.now(timezone.utc).isoformat()
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("[experiment] Flash succeeded.", file=sys.stderr)

    # ------------------------------------------------------------------ #
    # Step 4: RUN — UART capture
    # ------------------------------------------------------------------ #

    def run(self, stop_after: Optional[int] = None) -> Path:
        """Capture statistical results (CSV), or run the opt-in adaptive search (JSON)."""
        if self.cfg.adaptive.workflow.enabled:
            from riftv.adaptive_workflow import run_workflow
            return run_workflow(self.cfg, self.out_dir, progress=getattr(self, "adaptive_progress", None))
        if self.cfg.adaptive.enabled:
            return self.adaptive_search()
        import numpy as np
        import pandas as pd

        jsonl = self.out_dir / "results.jsonl"
        csv = self.out_dir / "results.csv"
        ctype = self.cfg.campaign.type
        mi = self.cfg.campaign.multi_injection
        is_multi = bool(mi and mi.enabled)
        groups_csv = self.artifacts.groups_csv if self.artifacts else None

        # Compute fault_count
        fault_count = 0
        if self.artifacts:
            if is_multi and groups_csv and groups_csv.exists():
                fault_count = len(pd.read_csv(groups_csv))
            elif self.artifacts.selected_csv.exists():
                fault_count = len(pd.read_csv(self.artifacts.selected_csv))

        # Compute image_count from subset .npz
        image_count = 0
        subset_path = self.cfg.subset_npz_path
        if subset_path.exists():
            subset = np.load(subset_path)
            for _k in ("labels", "y_test", "y"):
                if _k in subset:
                    image_count = len(subset[_k])
                    break

        print(f"[experiment] Capturing UART → {csv}", file=sys.stderr)
        ledger = None
        if self.cfg.balanced_dataset.enabled:
            from riftv.sfi_storage import SfiLedger, sfi_identity
            from riftv.balanced_dataset import verify_balanced
            verify_balanced(self.cfg)
            selected = pd.read_csv(self.out_dir / "selected_register_faults.csv")
            ledger = SfiLedger(self.out_dir, sfi_identity(self.cfg, self.out_dir), selected.fault_id, image_count,
                               crash_inference_threshold=self.cfg.serial.crash_inference_threshold)
            fault_count = len(selected)
            print(f"[experiment] Balanced SFI: {len(ledger.done)}/{fault_count * image_count} physically observed, "
                  f"{len(ledger.inferred)} inferred, {len(ledger.pending())} pending", file=sys.stderr)
        if ledger is not None and not ledger.pending():
            self.rebuild_csv()
        else:
            uart_capture(
                self.cfg.serial, jsonl, csv,
                fault_count=fault_count,
                image_count=image_count,
                stop_after=stop_after,
                campaign_type=ctype,
                is_multi=is_multi,
                groups_csv=groups_csv,
                **({"ledger": ledger} if ledger is not None else {}),
            )
        print(f"[experiment] Capture complete → {csv}", file=sys.stderr)
        manifest_path = self.out_dir / "run_manifest.json"
        if manifest_path.exists() and csv.exists():
            from riftv.adaptive_sfi import sha256
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["results_sha256"] = sha256(csv)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return csv

    def adaptive_audit(self) -> Path:
        from riftv.adaptive_campaign import AdaptiveCampaign
        return AdaptiveCampaign(self.cfg, self.out_dir,
                                progress=getattr(self, "adaptive_progress", None)).audit()

    def adaptive_pilot(self) -> Path:
        from riftv.adaptive_campaign import AdaptiveCampaign
        return AdaptiveCampaign(self.cfg, self.out_dir,
                                progress=getattr(self, "adaptive_progress", None)).search(pilot=True)

    def adaptive_search(self) -> Path:
        from riftv.adaptive_campaign import AdaptiveCampaign
        return AdaptiveCampaign(self.cfg, self.out_dir,
                                progress=getattr(self, "adaptive_progress", None)).search()

    def adaptive_evaluate(self) -> Path:
        from riftv.adaptive_campaign import AdaptiveCampaign
        return AdaptiveCampaign(self.cfg, self.out_dir,
                                progress=getattr(self, "adaptive_progress", None)).evaluate()

    # ------------------------------------------------------------------ #
    # Step 4b: REBUILD-CSV — regenerate results.csv from JSONL
    # ------------------------------------------------------------------ #

    def rebuild_csv(self, run_dir: Optional[Path] = None) -> Path:
        """Re-generate results.csv from results.jsonl in an existing run directory.

        Useful when the CSV column schema changed after a capture.
        """
        from riftv.uart import build_csv

        target = run_dir or self.out_dir
        jsonl = target / "results.jsonl"
        csv = target / "results.csv"
        ctype = self.cfg.campaign.type
        mi = self.cfg.campaign.multi_injection
        is_multi = bool(mi and mi.enabled)
        groups_csv = next(target.glob("*_fault_groups.csv"), None)

        if not jsonl.exists():
            raise FileNotFoundError(f"No JSONL found at {jsonl}")

        print(f"[experiment] Rebuilding CSV from {jsonl}...", file=sys.stderr)
        build_csv(jsonl, csv, campaign_type=ctype, is_multi=is_multi, groups_csv=groups_csv)
        print(f"[experiment] CSV rebuilt → {csv}", file=sys.stderr)
        return csv

    # ------------------------------------------------------------------ #
    # Step 5: ANALYZE — classify
    # ------------------------------------------------------------------ #

    def analyze(self, results_csv: Optional[Path] = None) -> Path | Dict[str, Path]:
        """Classify captured results. Returns the classified CSV path(s)."""
        if self.cfg.campaign.type == "hybrid" and results_csv is None:
            classified: Dict[str, Path] = {}
            for sub_type in ("register", "memory"):
                sub_dir = self.out_dir / sub_type
                csv = sub_dir / "results.csv"
                out = sub_dir / "classified_results.csv"
                if csv.exists():
                    print(f"[experiment] Classifying {sub_type}: {csv}...", file=sys.stderr)
                    classify_results(csv, out)
                    classified[sub_type] = out
                    print(f"[experiment] Classified {sub_type} → {out}", file=sys.stderr)
                else:
                    print(f"[experiment] Skipping {sub_type}: no results at {csv}", file=sys.stderr)
            return classified
        if results_csv is None:
            results_csv = self.out_dir / "results.csv"
        classified_csv = self.out_dir / "classified_results.csv"
        print(f"[experiment] Classifying {results_csv}...", file=sys.stderr)
        classify_results(results_csv, classified_csv)
        manifest_path = self.out_dir / "run_manifest.json"
        if manifest_path.exists():
            from riftv.adaptive_sfi import sha256

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["classified_results_sha256"] = sha256(classified_csv)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[experiment] Classified → {classified_csv}", file=sys.stderr)
        return classified_csv

    # ------------------------------------------------------------------ #
    # Step 5b: PHYSICAL ANALYSIS — model/RAM spatial analysis
    # ------------------------------------------------------------------ #

    def physical_analysis(
        self,
        run_dir: Optional[Path] = None,
        bin_size: int = 128,
    ) -> PhysicalAnalysisReport:
        """Run model-physical analysis on classified results.

        Returns a :class:`PhysicalAnalysisReport` with all tables.
        """
        target_dir = run_dir or self.out_dir
        print(f"[experiment] Running physical memory analysis on {target_dir}...", file=sys.stderr)
        report = generate_physical_report(target_dir, bin_size=bin_size)

        saved = report.save(target_dir)
        print(f"[experiment] Physical analysis: {len(saved)} files saved.", file=sys.stderr)
        print(report.summary(), file=sys.stderr)
        return report

    # ------------------------------------------------------------------ #
    # Step 5c: OVERHEAD — microFI-comparable injection-cost report
    # ------------------------------------------------------------------ #

    def overhead(
        self,
        run_dir: Optional[Path] = None,
        write_csv: bool = True,
        print_report: bool = True,
    ) -> OverheadReport:
        """Load the firmware-emitted overhead events for an existing run.

        Parses ``results.jsonl`` for ``overhead_summary`` and
        ``overhead_calibration`` events (emitted automatically when the
        campaign reaches its ``done`` command, and by
        :meth:`measure_overhead`).  Returns an
        :class:`~riftv.overhead.OverheadReport` and optionally writes
        ``overhead.csv`` next to the JSONL.

        Parameters
        ----------
        run_dir:
            Run directory containing ``results.jsonl``.  Defaults to the
            experiment's own ``out_dir``.
        write_csv:
            When True, writes ``overhead.csv`` alongside the JSONL.
        print_report:
            When True, prints the human-readable formatted report
            (microFI side-by-side included) to stderr.

        Returns
        -------
        OverheadReport

        Notes
        -----
        If the campaign was interrupted before reaching ``done`` the
        firmware never gets a chance to emit ``overhead_summary`` and
        the returned report will be empty.  In that case run
        :meth:`measure_overhead` directly to get a microFI-style
        differential calibration without re-running the full campaign.
        """
        target = run_dir or self.out_dir
        jsonl = target / "results.jsonl"
        print(f"[experiment] Loading overhead events from {jsonl}...", file=sys.stderr)
        report = load_overhead_report(jsonl)

        if not report.summaries and not report.calibrations:
            print(
                "[experiment] Warning: no overhead_summary / overhead_calibration "
                "events were found in this run.\n"
                "             The firmware only emits them when the campaign "
                "reaches the `done` command (i.e. it ran to completion) or\n"
                "             when measure_overhead() is invoked.  For an "
                "interrupted run, use:\n"
                "                 exp.measure_overhead(fault_idx=1, image_id=0, reps=200)",
                file=sys.stderr,
            )
            return report

        if print_report:
            print(report.format(), file=sys.stderr)

        if write_csv:
            csv_out = target / "overhead.csv"
            report.to_csv(csv_out)
            print(f"[experiment] Overhead CSV → {csv_out}", file=sys.stderr)

        return report

    # ------------------------------------------------------------------ #
    # Step 5d: MEASURE_OVERHEAD — microFI-style differential calibration
    # ------------------------------------------------------------------ #

    def measure_overhead(
        self,
        fault_idx: int = 0,
        image_id: int = 0,
        reps: int = 100,
        run_dir: Optional[Path] = None,
        skip_golden: bool = True,
        port: Optional[str] = None,
        timeout_s: float = 600.0,
    ) -> OverheadReport:
        """Trigger a microFI-style differential overhead calibration on
        the flashed board, then return the parsed report.

        Sends a ``measure_overhead`` command over the serial port to the
        firmware (must already be flashed for the current campaign type).
        The firmware runs *reps* baseline inferences (no FI) and *reps*
        inferences with the chosen fault on the same image, then emits
        an ``overhead_calibration`` event whose
        ``cycles_per_injection`` field is directly comparable to the
        ~1300 cycles / 8.1 µs figure published by the microFI paper.

        Parameters
        ----------
        fault_idx:
            Index into the campaign's fault list to inject.
        image_id:
            Image index from the test subset to use for every rep.
        reps:
            Number of inferences per phase (baseline + with-FI).  100
            is usually enough; larger values reduce noise.
        run_dir:
            Where to write ``overhead_calibration.jsonl`` and
            ``overhead.csv``.  Defaults to ``self.out_dir``.
        skip_golden:
            When True (default) sends ``skip_golden`` before the
            calibration command so the firmware unlocks job dispatch
            without running the full golden phase.
        port:
            Override the serial port; defaults to ``cfg.serial.port``.
        timeout_s:
            Maximum time to wait for the firmware to finish the
            calibration and report back.

        Returns
        -------
        OverheadReport
        """
        import json
        import time
        import serial

        target = Path(run_dir) if run_dir else self.out_dir
        target.mkdir(parents=True, exist_ok=True)
        jsonl_path = target / "overhead_calibration.jsonl"

        ser_port = port or self.cfg.serial.port
        baud = self.cfg.serial.baud
        print(
            f"[experiment] measure_overhead → port={ser_port} baud={baud} "
            f"fault_idx={fault_idx} image_id={image_id} reps={reps}",
            file=sys.stderr,
        )

        ser = serial.Serial(ser_port, baud, timeout=2.0)
        try:
            # Wait for boot announcement.
            boot_deadline = time.monotonic() + 30.0
            while time.monotonic() < boot_deadline:
                raw = ser.readline().decode("utf-8", errors="replace").strip()
                if not raw:
                    continue
                try:
                    if json.loads(raw).get("event") == "boot":
                        break
                except json.JSONDecodeError:
                    continue

            if skip_golden:
                ser.write((json.dumps({"cmd": "skip_golden"}) + "\n").encode("utf-8"))
                # Wait for the firmware to acknowledge.
                ack_deadline = time.monotonic() + 5.0
                while time.monotonic() < ack_deadline:
                    raw = ser.readline().decode("utf-8", errors="replace").strip()
                    if not raw:
                        continue
                    try:
                        if json.loads(raw).get("event") == "golden_done":
                            break
                    except json.JSONDecodeError:
                        continue

            cmd = {"cmd": "measure_overhead", "fi": fault_idx,
                   "img": image_id, "reps": reps}
            ser.write((json.dumps(cmd) + "\n").encode("utf-8"))
            print(f"[experiment] Sent {cmd}", file=sys.stderr)

            deadline = time.monotonic() + timeout_s
            seen_summary = False
            seen_calibration = False
            with jsonl_path.open("a", encoding="utf-8") as fh:
                while time.monotonic() < deadline:
                    raw = ser.readline().decode("utf-8", errors="replace").strip()
                    if not raw:
                        continue
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    evt = payload.get("event")
                    if evt not in ("overhead_summary", "overhead_calibration"):
                        continue
                    fh.write(json.dumps(payload) + "\n")
                    fh.flush()
                    print(
                        f"[experiment] {evt}: "
                        f"{payload.get('cycles_per_injection', '?')} cycles "
                        f"({payload.get('us_per_injection', '?')} µs)",
                        file=sys.stderr,
                    )
                    if evt == "overhead_summary":
                        seen_summary = True
                    if evt == "overhead_calibration":
                        seen_calibration = True
                    if seen_calibration and seen_summary:
                        break
        finally:
            ser.close()

        report = load_overhead_report(jsonl_path)
        print("\n" + report.format(), file=sys.stderr)
        csv_out = target / "overhead.csv"
        report.to_csv(csv_out)
        print(f"[experiment] Overhead CSV → {csv_out}", file=sys.stderr)
        return report

    # ------------------------------------------------------------------ #
    # Full pipeline
    # ------------------------------------------------------------------ #

    def execute(
        self,
        skip_build: bool = False,
        skip_flash: bool = False,
        stop_after: Optional[int] = None,
        verbose: bool = False,
    ) -> Path | Dict[str, Path]:
        """Run the full experiment pipeline: prepare → build → flash → run → analyze.

        Returns the path to the classified results CSV.
        For hybrid campaigns, returns a dict mapping sub-campaign name to CSV path.
        Adaptive campaigns return best_group.json; independent validation is evaluated explicitly.
        """
        if self.cfg.adaptive.workflow.enabled:
            from types import SimpleNamespace
            from riftv.adaptive_workflow import execute_steps
            steps = {"prepare", "adaptive-run"}
            if not skip_build:
                steps.add("build")
            if not skip_flash:
                steps.add("flash")
            return execute_steps(self.cfg, self.out_dir, steps,
                SimpleNamespace(mnist_pool=None, verbose=verbose, upload_port=None),
                getattr(self, "adaptive_progress", None))
        if self.cfg.transition_discovery.enabled and self.cfg.transition_discovery.mode != "manual":
            from riftv.transition_discovery import scan_transitions, format_profiles, generate_transition_configs
            profiles, _ = scan_transitions(self.cfg, self.out_dir)
            print(format_profiles(profiles))
            generate_transition_configs(self.cfg, self.out_dir, self.cfg._root / "generated")
            return self.out_dir / "transition_profiles.json"
        if self.cfg.adaptive.enabled:
            # Fail before build/flash if the required initial SFI is unauditable.
            from riftv.adaptive_campaign import AdaptiveCampaign
            from riftv.adaptive_sfi import import_sfi
            campaign = AdaptiveCampaign(self.cfg, self.out_dir)
            import_sfi(self.cfg, self.out_dir, campaign.split, strict=True)
        self.prepare()

        if self.cfg.campaign.type == "hybrid":
            return self._execute_hybrid(
                skip_build=skip_build, skip_flash=skip_flash,
                stop_after=stop_after, verbose=verbose,
            )

        if not skip_build:
            self.build(verbose=verbose)

        if not skip_flash:
            self.flash(verbose=verbose)

        if self.cfg.adaptive.enabled:
            return self.adaptive_search()
        self.run(stop_after=stop_after)
        return self.analyze()

    # ------------------------------------------------------------------ #
    # Hybrid: sequential register + memory sub-campaigns
    # ------------------------------------------------------------------ #

    def _execute_hybrid(
        self,
        skip_build: bool = False,
        skip_flash: bool = False,
        stop_after: Optional[int] = None,
        verbose: bool = False,
    ) -> Dict[str, Path]:
        """Run register and memory sub-campaigns sequentially on the target."""
        import numpy as np
        import pandas as pd

        results: Dict[str, Path] = {}

        for sub_type, artifacts in [
            ("register", self._reg_artifacts),
            ("memory", self._mem_artifacts),
        ]:
            sub_dir = self.out_dir / sub_type
            print(f"\n[experiment] {'='*50}", file=sys.stderr)
            print(f"[experiment]  Hybrid sub-campaign: {sub_type.upper()}", file=sys.stderr)
            print(f"[experiment] {'='*50}", file=sys.stderr)

            # Install sub-campaign headers into firmware src
            installed = install_headers(
                sub_type, artifacts.headers_dir, self.cfg.firmware_src_path,
            )
            print(f"[experiment] Installed {len(installed)} headers → {self.cfg.firmware_src_path}", file=sys.stderr)

            # Build
            if not skip_build:
                print(f"[experiment] Building firmware (env={sub_type})...", file=sys.stderr)
                pio_builder.build(self.cfg, sub_type, verbose=verbose)
                print(f"[experiment] Build succeeded.", file=sys.stderr)

            # Flash
            if not skip_flash:
                port = self.cfg.serial.port
                print(f"[experiment] Flashing via {port} (env={sub_type})...", file=sys.stderr)
                pio_builder.flash(self.cfg, sub_type, verbose=verbose)
                print(f"[experiment] Flash succeeded.", file=sys.stderr)

            # UART capture
            jsonl = sub_dir / "results.jsonl"
            csv = sub_dir / "results.csv"
            mi = self.cfg.campaign.multi_injection
            is_multi = bool(mi and mi.enabled)
            groups_csv_path = artifacts.groups_csv if artifacts else None

            # Compute fault_count / image_count for host-driven scheduler
            sub_fault_count = 0
            if artifacts:
                if is_multi and groups_csv_path and groups_csv_path.exists():
                    sub_fault_count = len(pd.read_csv(groups_csv_path))
                elif artifacts.selected_csv.exists():
                    sub_fault_count = len(pd.read_csv(artifacts.selected_csv))
            sub_image_count = 0
            subset_path = self.cfg.subset_npz_path
            if subset_path.exists():
                sub_image_count = len(np.load(subset_path)["labels"])

            print(f"[experiment] Capturing UART → {csv}", file=sys.stderr)
            uart_capture(
                self.cfg.serial, jsonl, csv,
                fault_count=sub_fault_count,
                image_count=sub_image_count,
                stop_after=stop_after,
                campaign_type=sub_type,
                is_multi=is_multi,
                groups_csv=groups_csv_path,
            )
            print(f"[experiment] Capture complete → {csv}", file=sys.stderr)

            # Classify
            classified = sub_dir / "classified_results.csv"
            print(f"[experiment] Classifying {csv}...", file=sys.stderr)
            classify_results(csv, classified)
            results[sub_type] = classified
            print(f"[experiment] {sub_type} classified → {classified}", file=sys.stderr)

        print(f"\n[experiment] {'='*50}", file=sys.stderr)
        print(f"[experiment]  Hybrid campaign complete", file=sys.stderr)
        print(f"[experiment] {'='*50}", file=sys.stderr)
        print(f"[experiment]   Register → {results.get('register')}", file=sys.stderr)
        print(f"[experiment]   Memory   → {results.get('memory')}", file=sys.stderr)
        return results
