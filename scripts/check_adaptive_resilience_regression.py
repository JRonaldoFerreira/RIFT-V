"""Compare current search/metrics with Git HEAD, without modifying historical runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types

from riftv.adaptive_search import AdaptiveSearch, RegisterFault, signature
from riftv.config import AdaptiveConfig, ExhaustiveConfig
from riftv.targeted_metrics import targeted_metrics


def historical_module(root, filename):
    result = subprocess.run(["git", "show", f"HEAD:riftv/{filename}.py"], cwd=root,
                            capture_output=True, text=True, check=True)
    name = f"riftv._baseline_{filename}"
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(result.stdout, name, "exec"), module.__dict__)
    return module


def compare(old, new):
    """Added diagnostic fields are allowed; original scientific fields must match."""
    if isinstance(old, dict):
        for key, value in old.items():
            if key != "physical_elapsed_s":
                compare(value, new[key])
    elif isinstance(old, list):
        assert len(old) == len(new)
        for before, after in zip(old, new):
            compare(before, after)
    else:
        assert old == new, (old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    baseline = historical_module(root, "adaptive_search")
    baseline_metrics = historical_module(root, "targeted_metrics")
    cfg = AdaptiveConfig(max_group_size=4, beam_width=3, max_group_evaluations=19,
                         random_seeds=[1337, 42, 2026],
                         exhaustive=ExhaustiveConfig(max_group_evaluations=30))
    assert not cfg.crash_policy.enabled
    coordinates = [(3, 0, 1, 16, b) for b in range(5)]
    coordinates += [(6, 0, 1, 16, b) for b in range(3)]
    histories = []
    for cls, fault_cls in ((baseline.AdaptiveSearch, baseline.RegisterFault), (AdaptiveSearch, RegisterFault)):
        calls = []
        def evaluate(group):
            calls.append(signature(RegisterFault(**vars(f)) for f in group))
            return dict(asr_integral=min(1., sum(f.bit + 1 for f in group) / 10),
                        preservation_integral=1 - len(group) / 10, availability=1., application_coverage=1.,
                        source_attempts=8, control_attempts=65)
        with tempfile.TemporaryDirectory(prefix="riftv_regression_") as directory:
            search = cls(cfg, [fault_cls(*v) for v in coordinates], evaluate, Path(directory), "regression")
            search.run()
            for seed in cfg.random_seeds:
                search.run("random", seed)
            search.run("exhaustive")
            histories.append({"calls": calls, "methods": search.methods, "cache": search.cache,
                              "events": search.events, "levels": search.levels, "summaries": search.summaries})
    compare(*histories)
    pilot = root / "runs/hardware_com3_pilot_20261202/observations.jsonl"
    import hashlib
    digest = hashlib.sha256(pilot.read_bytes()).hexdigest()
    observations = [json.loads(line) for line in pilot.read_text(encoding="utf-8").splitlines()]
    ids = list(dict.fromkeys(r["evaluation_id"] for r in observations))
    historical_groups = []
    for evaluation_id in ids:
        rows = [r for r in observations if r["evaluation_id"] == evaluation_id]
        size = len(json.loads(rows[0]["group_signature"]))
        before = baseline_metrics.targeted_metrics(rows, 1, 8, size)
        after = targeted_metrics(rows, 1, 8, size)
        compare(before, after)
        historical_groups.append({"group_size": size, "source_successes": after["target_successes"],
                                  "source_attempts": after["source_attempts"], "preserved": after["preserved"],
                                  "control_attempts": after["control_attempts"]})
    assert digest == hashlib.sha256(pilot.read_bytes()).hexdigest()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"baseline_commit": commit, "policy_enabled": False,
        "hil_executed": False, "scientific_fields_unchanged": True,
        "physical_groups": len(histories[1]["calls"]),
        "logical_evaluations": sum(map(len, histories[1]["methods"].values())),
        "historical_pilot": str(pilot), "historical_observations_sha256": digest,
        "historical_groups": historical_groups}, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
