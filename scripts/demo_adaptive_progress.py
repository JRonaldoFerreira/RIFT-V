"""Run real terminal telemetry with synthetic feedback, without serial or firmware.

From the repository: python scripts/demo_adaptive_progress.py --output validation/adaptive_progress_demo.txt
"""
import argparse
from pathlib import Path
import tempfile
import time

from riftv.adaptive_progress import AdaptiveProgress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--log-dir", type=Path, default=Path("validation/progress_demo"))
    parser.add_argument("--mode", choices=("auto", "plain", "off"), default="plain")
    parser.add_argument("--interval", type=float, default=.5)
    parser.add_argument("--slow-seconds", type=float, default=1.5)
    args = parser.parse_args()
    output = args.output.open("w", encoding="utf-8") if args.output else None
    progress = AdaptiveProgress(args.mode, args.interval, stream=output)
    try:
        progress.start(args.log_dir)
        progress({"event": "phase_started", "phase": "[INIT] Loading synthetic demo modules (NO HARDWARE)"})
        from riftv.adaptive_search import AdaptiveSearch, GroupDomain, RegisterFault
        from riftv.config import AdaptiveConfig, ExhaustiveConfig, TransitionDiscoveryConfig
        from riftv.transition_discovery import profiles_from_observations
        _run(progress, args, AdaptiveSearch, GroupDomain, RegisterFault,
             AdaptiveConfig, ExhaustiveConfig, TransitionDiscoveryConfig, profiles_from_observations)
    except BaseException as exc:
        progress.interrupted(f"{type(exc).__name__}: {exc}", args.log_dir)
        raise
    finally:
        progress.close()
        if output:
            output.close()


def _run(progress, args, AdaptiveSearch, GroupDomain, RegisterFault,
         AdaptiveConfig, ExhaustiveConfig, TransitionDiscoveryConfig, profiles_from_observations):
    pool = [RegisterFault(3, 0, 1, 16, bit) for bit in range(4)]
    cfg = AdaptiveConfig(max_group_size=3, beam_width=2, max_group_evaluations=9,
                         random_seeds=[42, 2026],
                         exhaustive=ExhaustiveConfig(max_group_evaluations=14))
    images = 74

    def evaluate(group):
        progress({"event": "evaluation_started", "total": images})
        for image in range(images):
            time.sleep(.01)  # Synthetic image latency; no hardware is accessed.
            progress({"event": "image_completed", "image": image, "completed": image + 1,
                      "total": images, "status": "ok", "partial": False,
                      "applied_mask": (1 << len(group)) - 1})
        return dict(asr_integral=sum(f.bit + 1 for f in group) / 12,
                    preservation_integral=1. - len(group) / 10,
                    availability=1., application_coverage=1.,
                    target_successes=sum(f.bit + 1 for f in group), source_attempts=12,
                    preserved=10 - len(group), control_attempts=10)

    progress({"event": "work_started", "category": "INIT", "phase": "Preparing SYNTHETIC discovery split"})
    time.sleep(args.slow_seconds)  # No new events: independent heartbeat must appear.
    progress({"event": "work_completed", "category": "INIT", "phase": "Synthetic split prepared"})
    progress({"event": "work_started", "category": "SFI", "phase": "SIMULATED SFI import; real campaigns are not read or run"})
    time.sleep(args.slow_seconds)
    progress({"event": "work_completed", "category": "SFI", "phase": "Synthetic SFI stage complete"})
    # Real profile calculations over synthetic observations: all 90 transitions.
    labels = list(range(10))
    grouped = {fault: [dict(image_id=i, label=i, golden_pred_class_ref=i,
                           pred_class=i, status="ok", inferred=False, dispatched=True,
                           injection_status="injected") for i in labels] for fault in pool}
    profiles_from_observations(grouped, dict(enumerate(labels)), labels, labels,
                               TransitionDiscoveryConfig(), cfg, progress=progress)
    progress({"event": "phase_started", "phase": "SIMULATED serial handshake wait; no serial port opened"})
    time.sleep(args.slow_seconds)
    progress({"event": "golden_started", "total": images})
    for n in range(images):
        progress({"event": "golden_image_completed", "completed": n + 1, "total": images})
    progress({"event": "golden_completed", "total": images})
    plan = {"beam": 9, "random:42": 9, "random:2026": 9, "exhaustive": 14}
    progress({"event": "campaign_started", "phase": "search (SYNTHETIC DEMO)",
              "target": "SIMULATED; no ESP32 connected", "port": "none", "transport": "none",
              "source": 1, "target_class": 8, "pool_size": len(pool), "max_size": 3,
              "images": images, "domain_size": GroupDomain(pool, 3).total, "plan": plan})
    with tempfile.TemporaryDirectory(prefix="riftv_progress_demo_") as directory:
        search = AdaptiveSearch(cfg, pool, evaluate, Path(directory), "synthetic-demo", progress)
        search.run()
        for seed in cfg.random_seeds:
            search.run("random", seed)
        search.run("exhaustive")
        progress({"event": "campaign_completed"})


if __name__ == "__main__":
    main()
