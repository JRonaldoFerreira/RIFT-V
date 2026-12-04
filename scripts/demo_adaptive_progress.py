"""Run real terminal telemetry with synthetic feedback, without serial or firmware.

From the repository: python scripts/demo_adaptive_progress.py --output validation/adaptive_progress_demo.txt
"""
import argparse
from pathlib import Path
import tempfile
import time

from riftv.adaptive_progress import AdaptiveProgress
from riftv.adaptive_search import AdaptiveSearch, GroupDomain, RegisterFault
from riftv.config import AdaptiveConfig, ExhaustiveConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output.open("w", encoding="utf-8") if args.output else None
    progress = AdaptiveProgress("plain", .5, stream=output)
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

    try:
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
    finally:
        progress.close()
        if output:
            output.close()


if __name__ == "__main__":
    main()
