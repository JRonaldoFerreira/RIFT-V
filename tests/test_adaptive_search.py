import pytest
import pandas as pd
from pathlib import Path

from riftv.adaptive_search import AdaptiveSearch, RegisterFault, canonical_group, selection_key, signature
from riftv.config import AdaptiveConfig


def fault(bit, op=3):
    return RegisterFault(op, 0, 1, 16, bit)


def test_canonical_and_invalid_groups():
    a, b = fault(6), fault(7)
    assert signature((a, b)) == signature((b, a))
    for group in ((), (a, a), (a, fault(7, op=6))):
        with pytest.raises(ValueError):
            canonical_group(group)
    for args in ((3, 0, 1, 31, 2), (3, 1, 1, 16, 2), (3, 0, 1, 16, 32), (3, 0, 1, 0, 2)):
        with pytest.raises(ValueError):
            RegisterFault(*args)


def test_determinism_budget_checkpoint_and_shared_cache(tmp_path):
    calls = []
    cfg = AdaptiveConfig(enabled=True, beam_width=2, max_group_evaluations=7, target_asr=1.)
    pool = [fault(i) for i in range(4)]
    def evaluate(group):
        calls.append(signature(group))
        return dict(asr_integral=sum(f.bit for f in group)/10, preservation_integral=1,
                    availability=1, application_coverage=1, source_attempts=2, control_attempts=2)
    first = AdaptiveSearch(cfg, pool, evaluate, tmp_path, "context")
    best = first.run()
    assert len(first.methods["beam"]) == 7
    assert len(calls) == len(set(calls)) == 7
    resumed = AdaptiveSearch(cfg, pool, evaluate, tmp_path, "context")
    assert resumed.run() == best
    assert len(calls) == 7
    resumed.run("random", 42)
    assert len(resumed.methods["random:42"]) == 7
    assert len(calls) == len(set(calls))
    other = AdaptiveSearch(cfg, pool, evaluate, tmp_path / "other", "context")
    other.run("random", 42)
    assert other.methods["random:42"] == resumed.methods["random:42"]
    with pytest.raises(ValueError, match="context"):
        AdaptiveSearch(cfg, pool, evaluate, tmp_path, "different firmware")


def test_pilot_and_directed_selection_tradeoffs():
    cfg = AdaptiveConfig(min_source_attempts=5, min_control_attempts=5,
                         max_unavailability=.2, min_application_coverage=.8)
    def score(success, preserved, size=1, *, attempts=8, controls=65,
              availability=1., coverage=1.):
        return dict(source_attempts=attempts, control_attempts=controls,
                    asr_integral=success / attempts, preservation_integral=preserved / controls,
                    availability=availability, application_coverage=coverage, group_size=size)
    single = score(8, 57)
    pilot_pair = score(8, 49, 2)
    assert selection_key(single, cfg) > selection_key(pilot_pair, cfg)
    # A synergistic pair beats either individual if it improves directed ASR.
    assert selection_key(score(8, 40, 2), cfg) > selection_key(score(7, 65), cfg)
    assert selection_key(score(7, 30), cfg) > selection_key(score(6, 65), cfg)
    assert selection_key(score(8, 57), cfg) > selection_key(score(8, 57, 2), cfg)
    assert selection_key(score(1, 65, attempts=1), cfg)[0] == 0
    assert selection_key(score(8, 57, 2, availability=.5), cfg)[0] == 0
    assert selection_key(score(8, 57, 2, coverage=.5), cfg)[0] == 0


def test_recorded_com3_pilot_prefers_single_fault():
    pilot = Path(__file__).resolve().parents[1] / "runs/hardware_com3_pilot_20261202/scores.csv"
    rows = pd.read_csv(pilot).to_dict("records")
    assert len(rows) == 2
    single, pair = sorted(rows, key=lambda row: row["group_size"])
    assert (single["target_successes"], single["source_attempts"], single["preserved"],
            single["control_attempts"]) == (8, 8, 57, 65)
    assert (pair["target_successes"], pair["source_attempts"], pair["preserved"],
            pair["control_attempts"]) == (8, 8, 49, 65)
    assert selection_key(single, AdaptiveConfig()) > selection_key(pair, AdaptiveConfig())


def test_budget_stop_continues_after_perfect_asr_and_exhaustive_is_complete(tmp_path):
    cfg = AdaptiveConfig(beam_width=2, max_group_evaluations=6, stop_policy="budget")
    pool = [fault(i) for i in range(3)]
    def evaluate(group):
        return dict(asr_integral=1., preservation_integral=sum(f.bit for f in group) / 10,
                    availability=1., application_coverage=1., source_attempts=8,
                    control_attempts=65)
    search = AdaptiveSearch(cfg, pool, evaluate, tmp_path, "context")
    search.run("beam")
    assert len(search.methods["beam"]) == 6
    assert len(search.cache) == 6
    search.run("exhaustive")
    assert len(search.methods["exhaustive"]) == 6
    # The complete reference has an independent budget.
    reference = AdaptiveSearch(AdaptiveConfig(max_group_evaluations=5), pool, evaluate,
                               tmp_path / "small", "context")
    reference.run("exhaustive")
    assert reference.summaries["exhaustive"]["exhaustive_complete"]
