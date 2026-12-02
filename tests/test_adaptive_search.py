import pytest

from riftv.adaptive_search import AdaptiveSearch, RegisterFault, canonical_group, signature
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
