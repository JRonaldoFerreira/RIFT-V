from dataclasses import replace
import json

import pytest

from riftv.adaptive_search import AdaptiveSearch, RegisterFault, signature, diverse_seed_rows
from riftv.config import AdaptiveConfig, ExhaustiveConfig
from test_adaptive_multilevel import score, faults


def test_nonmonotonic_weak_singles_pair_and_capacity_fill(tmp_path):
    pool = faults(6)
    cfg = AdaptiveConfig(max_group_size=2, beam_width=1, diverse_beam_width=2,
                         max_group_evaluations=21, exhaustive=ExhaustiveConfig(max_group_evaluations=21))
    def objective(group):
        bits = tuple(f.bit for f in group)
        return {**score(group, 1. if bits == (4, 5) else .5 if bits == (0,) else 0.), "dispatched": 4}
    search = AdaptiveSearch(cfg, pool, objective, tmp_path, "nonmonotonic")
    assert search.run("beam")["asr_integral"] == .5
    assert search.run("diverse")["asr_integral"] == 1.
    assert search.run("random", 42)["asr_integral"] == 1.
    assert search.run("exhaustive")["asr_integral"] == 1.
    assert search.summaries["diverse"]["domain_complete"]
    assert search.summaries["diverse"]["unused_budget"] == 0
    assert search.summaries["beam"]["unused_budget"] == 10
    assert sum(s["physical_inferences_dispatched"] for s in search.summaries.values()) == len(search.cache)*4
    assert search.summaries["exhaustive"]["cache_results"] == 21
    assert search.summaries["random:42"]["candidates_generated"] == 21
    assert search.summaries["random:42"]["candidates_discarded"] == 0


def test_no_discriminating_information_reproducible_not_lexicographic(tmp_path):
    cfg = AdaptiveConfig(max_group_size=3, max_group_evaluations=16, diverse_beam_width=4)
    pool = faults(4, 3) + faults(4, 6)
    searches = []
    for directory in ("a", "b"):
        search = AdaptiveSearch(cfg, pool, lambda g: score(g, 0.), tmp_path / directory, "ties")
        search.run("diverse")
        searches.append(search)
    assert searches[0].methods == searches[1].methods
    assert len(searches[0].methods["diverse"]) == 16
    assert searches[0].summaries["diverse"]["candidate_selection_policy"].startswith("seeded_context")
    assert all(v["generated_not_evaluated"] >= 0 for v in searches[0].summaries["diverse"]["levels"].values())
    assert {searches[0].cache[k]["faults"][0]["op"] for k in searches[0].levels["diverse"]["1"]} == {3, 6}


@pytest.mark.parametrize("interrupt_at", [9, 14, 20, 24, 26])
def test_diverse_resume_midlevel_or_budget_fill(tmp_path, interrupt_at):
    cfg = AdaptiveConfig(max_group_size=4, max_group_evaluations=28, diverse_beam_width=1)
    pool = faults(4, 3) + faults(4, 6)
    calls = []
    def evaluate(group):
        if len(calls) == interrupt_at:
            raise InterruptedError("synthetic stop")
        calls.append(signature(group))
        return score(group, 0.)
    out = tmp_path / "interrupted"
    first = AdaptiveSearch(cfg, pool, evaluate, out, "resume")
    with pytest.raises(InterruptedError):
        first.run("diverse")
    resumed = AdaptiveSearch(cfg, pool, lambda g: score(g, 0.), out, "resume")
    resumed.run("diverse")
    clean = AdaptiveSearch(cfg, pool, lambda g: score(g, 0.), tmp_path / "clean", "resume")
    clean.run("diverse")
    assert resumed.methods == clean.methods
    assert resumed.levels == clean.levels
    assert len(resumed.methods["diverse"]) == 28
    assert resumed.costs("diverse")["physical_group_attempts"] == 29
    with pytest.raises(ValueError, match="differs"):
        AdaptiveSearch(replace(cfg, seed=99), pool, score, out, "resume")


def test_pool_contexts_weak_seeds_and_best_individual_retained():
    ranking = [{"fault": dict(op=op, slot=0, slots=1, reg=reg, bit=bit), "asr_integral": 0.}
               for op in (3, 6, 9) for reg in (9, 16) for bit in range(10)]
    selected = diverse_seed_rows(ranking, 12, 42)
    assert selected[0] is ranking[0]
    assert selected == diverse_seed_rows(ranking, 12, 42)
    assert len({(r["fault"]["op"], r["fault"]["reg"]) for r in selected}) == 6


def test_truncated_exhaustive_does_not_count_unvisited_candidates(tmp_path):
    cfg = AdaptiveConfig(max_group_size=2, max_group_evaluations=10,
                         exhaustive=ExhaustiveConfig(max_group_evaluations=2))
    search = AdaptiveSearch(cfg, faults(6), score, tmp_path, "truncated")
    search.run("exhaustive")
    summary = search.summaries["exhaustive"]
    assert summary["logical_evaluations"] == summary["candidates_generated"] == 2
    assert summary["candidates_discarded"] == 0
    assert summary["levels"][1]["valid_not_evaluated"] == 4
    assert not summary["exhaustive_complete"]
