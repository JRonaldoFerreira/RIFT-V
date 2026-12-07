#!/usr/bin/env python3
"""CLI entry point for RIFT-V experiments.

Usage examples:

    # Recommended Adaptive RegisterFI: prepare/build/flash, then complete campaign:
    riftv configs/adaptive_experiment.yaml --step prepare --step build --step flash
    riftv configs/adaptive_experiment.yaml --step adaptive-run

    # Repeat adaptive-run to resume; regenerate the report without hardware:
    riftv configs/adaptive_experiment.yaml --step adaptive-report

    # Full pipeline (prepare -> build -> flash -> run -> analyze):
    riftv configs/registerfi_example.yaml

    # Prepare only (generate population + headers):
    riftv configs/memoryfi_example.yaml --step prepare

    # Build + flash only (headers must already be installed):
    riftv configs/registerfi_example.yaml --step build --step flash

    # Capture only (firmware must already be flashed):
    riftv configs/registerfi_example.yaml --step run

    # Rebuild CSV from JSONL (e.g. after column schema change):
    riftv configs/memoryfi_example.yaml --step rebuild-csv --run-dir runs/my_run

    # Analyze existing results:
    riftv configs/registerfi_example.yaml --step analyze --results runs/my_run/results.csv

    # Generate a microFI-comparable overhead report from a finished run:
    riftv configs/registerfi_example.yaml --step overhead --run-dir runs/my_run

    # Trigger a microFI-style differential calibration on the flashed
    # board (does not require a full campaign):
    riftv configs/registerfi_example.yaml --step measure-overhead \\
          --overhead-fault 1 --overhead-image 0 --overhead-reps 100
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _shell_arguments(values):
    if os.name == "nt":
        from subprocess import list2cmdline
        return list2cmdline([str(value) for value in values])
    from shlex import join
    return join([str(value) for value in values])


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="riftv",
        description="RIFT-V - Runtime-aware statistical fault injection for TinyML on RISC-V",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", type=Path, help="Path to experiment YAML config")
    parser.add_argument(
        "--step",
        action="append",
        choices=[
            "prepare", "build", "flash", "run", "rebuild-csv",
            "analyze", "overhead", "measure-overhead", "all",
            "adaptive-audit", "adaptive-pilot", "adaptive-search", "adaptive-evaluate",
            "adaptive-run", "adaptive-report",
            "balanced-dataset", "sfi-plan", "sfi-status", "adaptive-transition-scan",
            "adaptive-transition-generate", "validation-dataset", "compare-experiments",
        ],
        help="Steps (default: all). Recommended adaptive-run audits, diagnoses, searches, freezes, validates and reports; repeat to resume. adaptive-report is offline. Can be repeated.",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose PlatformIO output")
    parser.add_argument("--adaptive-progress", choices=("auto", "plain", "off"), default=None,
                        help="Adaptive terminal progress (default: YAML setting or auto)")
    parser.add_argument("--adaptive-progress-interval", type=float, default=None, metavar="SECONDS",
                        help="Periodic heartbeat and progress interval in seconds (default: 2)")
    parser.add_argument("--stop-after", type=int, default=None, help="Stop UART capture after N messages")
    parser.add_argument("--results", type=Path, default=None, help="Existing results CSV for analyze step")
    parser.add_argument("--run-dir", type=Path, default=None, help="Run directory for rebuild-csv, analyze or adaptive resume/evaluate")
    parser.add_argument("--upload-port", type=str, default=None, help="Override serial upload port")
    parser.add_argument("--mnist-pool", type=Path, help="Official MNIST NPZ (x_test/y_test); default local Keras cache")
    parser.add_argument("--transition", action="append", metavar="X:Y", help="Choose a directed MNIST transition; repeatable")
    parser.add_argument("--selection-mode", choices=("manual", "recommendation", "automatic"), help="Host-only YAML generation policy")
    parser.add_argument("--generated-dir", type=Path, default=Path("configs/generated_search_validation_v2"), help="Generated transition YAML destination")
    parser.add_argument("--compare-run", action="append", type=Path, help="Completed adaptive run for comparison; repeatable")
    parser.add_argument(
        "--overhead-fault", type=int, default=0,
        help="Fault index to use for the differential overhead calibration (default 0).",
    )
    parser.add_argument(
        "--overhead-image", type=int, default=0,
        help="Image index to use for the differential overhead calibration (default 0).",
    )
    parser.add_argument(
        "--overhead-reps", type=int, default=100,
        help="Number of repetitions per phase in the differential overhead calibration (default 100).",
    )
    args = parser.parse_args()

    adaptive = any(step.startswith("adaptive-") for step in (args.step or []))
    progress = None
    try:
        if adaptive:
            from riftv.adaptive_progress import AdaptiveProgress
            # Lightweight YAML preflight honors YAML off before any presentation.
            # Experiment/config validation still runs below, under the monitor.
            import yaml
            preflight = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
            settings = preflight.get("adaptive_progress", {})
            consolidated = ((preflight.get("adaptive") or {}).get("workflow") or {}).get("enabled") is True
            mode = args.adaptive_progress if args.adaptive_progress is not None else settings.get("mode", "auto")
            interval = (args.adaptive_progress_interval if args.adaptive_progress_interval is not None
                        else settings.get("interval_s", 2.))
            try:
                progress = AdaptiveProgress(mode, interval)
            except ValueError as exc:
                parser.error(str(exc))
            progress.resume_command = "python -m riftv.cli " + _shell_arguments(sys.argv[1:])
            progress.start()
            progress({"event": "phase_started", "phase": "[RIFT-V] Starting adaptive campaign"})
            if args.run_dir:
                progress({"event": "phase_started", "phase": "[INIT] Checking run directory: " + str(args.run_dir)})
                progress.attach_log(args.run_dir / "audit" if consolidated else args.run_dir)
        _execute(args, parser, progress)
    except BaseException as exc:
        if progress and not getattr(progress, "failure_reported", False):
            progress.interrupted(f"{type(exc).__name__}: {exc}", getattr(progress, "run_dir", args.run_dir))
        if isinstance(exc, KeyboardInterrupt):
            raise SystemExit(130) from None
        raise
    finally:
        if progress:
            progress.close()


def _execute(args, parser, progress):
    if progress:
        progress({"event": "phase_started", "phase": "[INIT] Loading experiment configuration..."})
    from riftv.config import load_config
    cfg = load_config(args.config)
    if args.adaptive_progress is not None or args.adaptive_progress_interval is not None:
        from riftv.config import AdaptiveProgressConfig
        try:
            cfg.adaptive_progress = AdaptiveProgressConfig(
                mode=args.adaptive_progress if args.adaptive_progress is not None else cfg.adaptive_progress.mode,
                interval_s=(args.adaptive_progress_interval if args.adaptive_progress_interval is not None
                            else cfg.adaptive_progress.interval_s))
        except ValueError as exc:
            parser.error(str(exc))
    if progress:
        progress({"event": "phase_started", "phase": "[INIT] Loading Python experiment modules..."})
    from riftv.experiment import Experiment
    exp = Experiment(cfg)
    exp.adaptive_progress = progress
    if args.run_dir:
        exp.out_dir = args.run_dir.resolve()

    if progress:
        progress.run_dir = exp.out_dir
        if args.run_dir is None and progress.resume_command:
            progress.resume_command += " " + _shell_arguments(["--run-dir", exp.out_dir])
        progress.attach_log(exp.out_dir / "audit" if cfg.adaptive.workflow.enabled else exp.out_dir)
        progress({"event": "phase_started", "phase": "[INIT] Checking run directory: " + str(exp.out_dir)})
    steps = set(args.step) if args.step else {"all"}
    if cfg.adaptive.workflow.enabled:
        from riftv.adaptive_workflow import execute_steps
        print(execute_steps(cfg, exp.out_dir, steps, args, progress))
        return
    if steps & {"adaptive-run", "adaptive-report"}:
        parser.error("adaptive-run/adaptive-report require adaptive.workflow.enabled in the main YAML.")

    if "balanced-dataset" in steps:
        from riftv.balanced_dataset import prepare_balanced
        print(prepare_balanced(cfg, args.mnist_pool))
    if "sfi-plan" in steps:
        import json
        from riftv.sfi_plan import campaign_plan
        print(json.dumps(campaign_plan(cfg, exp.out_dir), indent=2))
    if "sfi-status" in steps:
        path = exp.out_dir / "sfi_checkpoint.json"
        print(path.read_text(encoding="utf-8") if path.exists() else "SFI not started; no checkpoint")
    if "adaptive-transition-scan" in steps:
        from riftv.transition_discovery import scan_transitions, format_profiles
        profiles, _ = scan_transitions(cfg, exp.out_dir, progress=progress.callback if progress else None)
        print(format_profiles(profiles))
    if "adaptive-transition-generate" in steps:
        from riftv.transition_discovery import generate_transition_configs
        try:
            pairs = [tuple(map(int, value.split(":"))) for value in args.transition] if args.transition else None
            if pairs and any(len(pair) != 2 for pair in pairs):
                raise ValueError("Expected X:Y")
        except ValueError:
            parser.error("--transition expects X:Y, e.g. --transition 3:4")
        paths = generate_transition_configs(cfg, exp.out_dir, args.generated_dir, pairs, args.selection_mode)
        print("\n".join(map(str, paths)) if paths else "Recommendation mode: inspect ranking, then choose --transition X:Y; no hardware started.")
    if "validation-dataset" in steps:
        from riftv.adaptive_validation import prepare_validation, validation_data
        from riftv.balanced_dataset import mnist_pool
        path = cfg.resolve_path(cfg.adaptive.validation.subset_npz)
        if path.exists():
            validation_data(cfg)
            print(path)
        else:
            print(prepare_validation(cfg, mnist_pool(cfg, args.mnist_pool)))
    if "compare-experiments" in steps:
        from riftv.transition_discovery import compare_experiments
        if not args.compare_run:
            parser.error("compare-experiments requires --compare-run")
        compare_experiments(args.compare_run, exp.out_dir)
        print(exp.out_dir / "experiments_comparison.csv")

    if "all" in steps:
        exp.execute(verbose=args.verbose, stop_after=args.stop_after)
        return

    # Hybrid campaigns require the orchestrated pipeline in
    # Experiment._execute_hybrid (build → flash → run for register, then
    # for memory).  Running flash/run/analyze individually only exercises
    # the register sub-campaign and silently drops the memory side, so we
    # block those steps here and steer the user to the full pipeline.
    if cfg.campaign.type == "hybrid":
        unsafe = steps & {
            "build", "flash", "run", "analyze", "rebuild-csv",
            "overhead", "measure-overhead",
        }
        if unsafe:
            print(
                "[riftv] Hybrid campaigns must be driven through the full "
                "pipeline (sequential register + memory builds, flashes, "
                "captures and classifications). Individual --step "
                f"{sorted(unsafe)} would only execute the register half.\n"
                "        Run without --step:\n"
                f"            riftv {args.config}\n"
                "        Or use --step prepare to (re)generate headers only.",
                file=sys.stderr,
            )
            raise SystemExit(2)

    if "prepare" in steps:
        exp.prepare()

    if "build" in steps:
        exp.build(verbose=args.verbose)

    if "flash" in steps:
        exp.flash(upload_port=args.upload_port, verbose=args.verbose)

    if "run" in steps:
        exp.run(stop_after=args.stop_after)

    for step, action in (("adaptive-audit", exp.adaptive_audit),
                         ("adaptive-pilot", exp.adaptive_pilot),
                         ("adaptive-search", exp.adaptive_search),
                         ("adaptive-evaluate", exp.adaptive_evaluate)):
        if step in steps:
            print(action())

    if "rebuild-csv" in steps:
        exp.rebuild_csv(run_dir=args.run_dir)

    if "analyze" in steps:
        run_dir = args.run_dir
        results = args.results
        if run_dir and not results:
            results = run_dir / "results.csv"
        exp.analyze(results_csv=results)

    if "overhead" in steps:
        from riftv.overhead import load_overhead_report

        run_dir = args.run_dir or exp.out_dir
        jsonl = run_dir / "results.jsonl"
        report = load_overhead_report(jsonl)
        print(report.format())
        csv_out = run_dir / "overhead.csv"
        report.to_csv(csv_out)
        print(f"\n[overhead] CSV written → {csv_out}", file=sys.stderr)

    if "measure-overhead" in steps:
        _run_measure_overhead(
            cfg,
            fault_idx=args.overhead_fault,
            image_id=args.overhead_image,
            reps=args.overhead_reps,
            run_dir=args.run_dir or exp.out_dir,
        )


def _run_measure_overhead(cfg, fault_idx: int, image_id: int, reps: int, run_dir: Path) -> None:
    """Send a measure_overhead command to the flashed firmware and
    persist the resulting events.

    Assumes the firmware is already flashed for the active campaign
    type.  Use ``riftv config --step flash`` first if needed.
    """
    import json
    import sys
    import time
    import serial

    from riftv.overhead import load_overhead_report

    port = cfg.serial.port
    baud = cfg.serial.baud
    print(
        f"[measure-overhead] Opening {port} @ {baud} baud, "
        f"fault_idx={fault_idx} image_id={image_id} reps={reps}",
        file=sys.stderr,
    )

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / "overhead_calibration.jsonl"

    ser = serial.Serial(port, baud, timeout=2.0)
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            raw = ser.readline().decode("utf-8", errors="replace").strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if payload.get("event") == "boot":
                break

        cmd = {"cmd": "skip_golden"}
        ser.write((json.dumps(cmd) + "\n").encode("utf-8"))

        cmd = {"cmd": "measure_overhead", "fi": fault_idx,
               "img": image_id, "reps": reps}
        ser.write((json.dumps(cmd) + "\n").encode("utf-8"))
        print(f"[measure-overhead] Sent {cmd}", file=sys.stderr)

        deadline = time.monotonic() + 600.0
        with jsonl_path.open("a", encoding="utf-8") as fh:
            seen_summary = False
            seen_calibration = False
            while time.monotonic() < deadline:
                raw = ser.readline().decode("utf-8", errors="replace").strip()
                if not raw:
                    continue
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                evt = payload.get("event")
                if evt in ("overhead_summary", "overhead_calibration"):
                    fh.write(json.dumps(payload) + "\n")
                    fh.flush()
                    print(
                        f"[measure-overhead] {evt}: "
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
    print("\n" + report.format())
    csv_out = run_dir / "overhead.csv"
    report.to_csv(csv_out)
    print(f"\n[measure-overhead] CSV written → {csv_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
