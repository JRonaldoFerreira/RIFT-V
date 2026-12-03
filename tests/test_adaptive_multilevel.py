"""Synthetic feedback, budget, domain and resume tests; no physical HIL claims."""
from dataclasses import replace
import itertools
import json
import pytest

from riftv.adaptive_search import (
    AdaptiveSearch, GroupDomain, RegisterFault, canonical_group, signature,
    validate_search_budget, comparison_pool,
)
from riftv.config import AdaptiveConfig, ExhaustiveConfig, load_config
from riftv.adaptive_protocol import DynamicClient, ProtocolError, MAX_LINE_BYTES
from riftv.targeted_metrics import targeted_metrics
from test_adaptive_protocol import FirmwareMock


def faults(n, op=3):
    return [RegisterFault(op, 0, 1, 16, i) for i in range(n)]


def score(group, asr=.5):
    return dict(asr_integral=asr, preservation_integral=1., availability=1.,
                application_coverage=1., source_attempts=8, control_attempts=65)


def test_main_ninety_budget_and_level_diagnostics(tmp_path):
    cfg = AdaptiveConfig(max_group_size=4, beam_width=4, max_group_evaluations=90)
    search = AdaptiveSearch(cfg, faults(12), score, tmp_path, "synthetic90")
    search.run("beam")
    search.run("random", 42)
    assert len(search.methods["beam"]) == len(search.methods["random:42"]) == 90
    summary = search.summaries["beam"]
    assert summary["budget_after_individuals"] == 78
    assert [summary["levels"][k]["evaluated"] for k in range(1, 5)] == [12, 26, 26, 26]
    assert sum(v["valid_groups"] for v in summary["levels"].values()) == 793
    assert summary["unused_budget"] == 0
    assert sum(v["not_generated_by_beam"] + v["generated_not_evaluated"]
               for v in summary["levels"].values()) == 793 - 90


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 32])
def test_yaml_cardinality_and_build_capacity(adaptive_fixture, tmp_path, size):
    import yaml
    from riftv.builder import _generate_ini, _context_fingerprint
    cfg, _, raw = adaptive_fixture
    raw["adaptive"]["max_group_size"] = size
    raw["adaptive"]["max_group_evaluations"] = 36
    path = tmp_path / "size.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path)
    project = tmp_path / "build"
    project.mkdir()
    assert f"-DMULTI_FI_MAX_COUNT={size}" in _generate_ini(cfg, project, "registerfi").read_text()
    fingerprint = _context_fingerprint(cfg, "registerfi")
    cfg.adaptive.max_group_size = 1 if size != 1 else 2
    assert fingerprint != _context_fingerprint(cfg, "registerfi")


@pytest.mark.parametrize("size", [0, -1, 33, 2.5, True, "4"])
def test_invalid_cardinality(adaptive_fixture, size):
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.max_group_size = size
    with pytest.raises(ValueError, match="max_group_size"):
        cfg.adaptive.validate(cfg.campaign)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5])
def test_all_levels_and_beam_width(tmp_path, size):
    cfg = AdaptiveConfig(max_group_size=size, beam_width=2, max_group_evaluations=30)
    search = AdaptiveSearch(cfg, faults(6), lambda g: score(g, len(g)/10), tmp_path, "sim")
    best = search.run()
    assert best["group_size"] == size
    assert set(map(int, search.levels["beam"])) == set(range(1, size+1))
    for k, beam in search.levels["beam"].items():
        assert len(beam) <= cfg.beam_width
        assert all(search.cache[key]["group_size"] == int(k) for key in beam)
    for event in search.events:
        if event["event"] == "evaluation" and event["cardinality"] > 1:
            parent = event["predecessor"]
            assert parent in search.levels["beam"][str(event["cardinality"]-1)]
            assert set(RegisterFault(**f) for f in json.loads(parent)) < set(
                RegisterFault(**f) for f in json.loads(event["signature"]))


def test_feedback_changes_triple_discovery_and_global_best(tmp_path):
    pool = faults(5)
    cfg = AdaptiveConfig(max_group_size=3, beam_width=1, max_group_evaluations=14)
    def run(pair, path):
        def evaluate(g):
            bits = tuple(f.bit for f in g)
            value = .1 if len(g) == 1 else .2
            if bits == (0,):
                value = .3
            if bits == pair:
                value = .8
            if bits == (0, 3, 4):
                value = 1.
            return score(g, value)
        search = AdaptiveSearch(cfg, pool, evaluate, path, "sim")
        return search, search.run()
    first, best = run((0, 3), tmp_path / "first")
    second, other = run((0, 1), tmp_path / "second")
    assert best["asr_integral"] == 1. and best["group_size"] == 3
    assert other["asr_integral"] == .8
    assert signature((pool[0], pool[3], pool[4])) not in second.methods["beam"]
    assert first.levels["beam"]["2"] != second.levels["beam"]["2"]
    search = AdaptiveSearch(cfg, pool, lambda g: score(g, 1./len(g)), tmp_path / "single", "sim")
    assert search.run()["group_size"] == 1
    assert search.cache[search.beam[0]]["group_size"] == 3


def test_reserved_budget_cache_and_independent_random_seeds(tmp_path):
    cfg = AdaptiveConfig(max_group_size=5, beam_width=2, max_group_evaluations=12,
                         exhaustive=ExhaustiveConfig(max_group_evaluations=63))
    pool = faults(6)
    search = AdaptiveSearch(cfg, pool, score, tmp_path, "sim")
    search.run()
    assert all(str(k) in search.levels["beam"] for k in range(1, 6))
    assert len(search.methods["beam"]) <= 12
    for seed in (42, 2026):
        search.run("random", seed)
        assert len(search.methods[f"random:{seed}"]) == 12
        assert search.summaries[f"random:{seed}"]["logical_evaluations"] == 12
        fresh = AdaptiveSearch(cfg, pool, score, tmp_path / str(seed), "sim")
        fresh.run("random", seed)
        assert fresh.methods[f"random:{seed}"] == search.methods[f"random:{seed}"]
    physical = len(search.cache)
    search.run("exhaustive")
    assert len(search.cache) == 62  # excludes the six-member group
    assert sum(s["physical_evaluations"] for s in search.summaries.values()) == len(search.cache)
    assert search.summaries["exhaustive"]["physical_evaluations"] == len(search.cache)-physical
    assert search.summaries["exhaustive"]["exhaustive_complete"]


def test_exact_domain_counts_dedup_and_lazy_uniform_permutation():
    pool = faults(5) + faults(3, op=6)
    domain = GroupDomain(pool + pool, 4)
    assert domain.counts == {1: 8, 2: 13, 3: 11, 4: 5}
    groups = list(domain.groups())
    assert len(groups) == domain.total == 37
    assert len(set(groups)) == 37
    assert list(domain.at(i, min_size=1) for i in range(37)) == groups
    assert set(domain.random_groups(42)) == set(domain.groups(2))
    assert len(list(domain.random_groups(42))) == 29
    assert list(domain.random_groups(42)) == list(domain.random_groups(42))
    assert signature(reversed(faults(5))) == signature(faults(5))
    with pytest.raises(ValueError):
        canonical_group(faults(5) + [faults(5)[2]])
    # Huge domain: requesting a few ranks never constructs a list of combinations.
    large = [RegisterFault(3, 0, 1, reg, bit) for reg in range(3, 15) for bit in range(32)]
    huge = GroupDomain(large, 32)
    assert huge.total > 10**30
    assert len(list(itertools.islice(huge.random_groups(42), 3))) == 3


def test_validation_and_nonrestrictive_warning(tmp_path):
    pool = faults(5)
    with pytest.raises(ValueError, match="at least 8"):
        validate_search_budget(AdaptiveConfig(max_group_size=4, max_group_evaluations=7),
                               GroupDomain(pool, 4))
    cfg = AdaptiveConfig(max_group_size=1, max_group_evaluations=5)
    with pytest.warns(UserWarning, match="not restrictive"):
        search = AdaptiveSearch(cfg, pool, score, tmp_path, "sim")
    search.run()
    assert search.summaries["beam"]["stop_reason"] == "domain_exhausted"


def test_exhaustive_incomplete_and_explicit_reduced_domain(tmp_path):
    cfg = AdaptiveConfig(max_group_size=3, max_group_evaluations=7,
                         exhaustive=ExhaustiveConfig(max_group_evaluations=8))
    search = AdaptiveSearch(cfg, faults(5), score, tmp_path, "sim")
    search.run("exhaustive")
    assert len(search.methods["exhaustive"]) == 8
    assert not search.summaries["exhaustive"]["exhaustive_complete"]
    assert search.summaries["exhaustive"]["stop_reason"] == "budget_exhausted"
    cfg.exhaustive = ExhaustiveConfig(domain="reduced_pool", pool_size=3, max_group_evaluations=7)
    reduced = AdaptiveSearch(cfg, faults(5), score, tmp_path / "reduced", "sim")
    reduced.run()
    reduced.run("random", 42)
    reduced.run("exhaustive")
    assert reduced.pool == faults(3)
    assert reduced.summaries["exhaustive"]["exhaustive_complete"]
    assert all(set(k) <= set(reduced.cache) for k in reduced.methods.values())
    cfg.exhaustive.pool_size = 9
    with pytest.raises(ValueError, match="effective SFI pool"):
        comparison_pool(cfg, faults(5))


@pytest.mark.parametrize("method,seed", [("beam", None), ("random", 42), ("exhaustive", None)])
def test_interrupted_resume_and_incompatible_checkpoint(tmp_path, method, seed):
    cfg = AdaptiveConfig(max_group_size=4, beam_width=2, max_group_evaluations=14)
    pool = faults(6)
    calls = []
    def interrupted(g):
        if len(calls) == 9:
            raise InterruptedError("simulated interruption")
        calls.append(signature(g))
        return score(g, sum(f.bit for f in g)/100)
    search = AdaptiveSearch(cfg, pool, interrupted, tmp_path, "sim")
    with pytest.raises(InterruptedError):
        search.run(method, seed)
    committed = set(search.cache)
    resumed_calls = []
    def evaluate(g):
        resumed_calls.append(signature(g))
        return score(g, sum(f.bit for f in g)/100)
    resumed = AdaptiveSearch(cfg, pool, evaluate, tmp_path, "sim")
    best = resumed.run(method, seed)
    assert not committed.intersection(resumed_calls)
    fresh = AdaptiveSearch(cfg, pool, evaluate, tmp_path / "fresh", "sim")
    assert fresh.run(method, seed) == best
    assert resumed.methods == fresh.methods
    method_id = method if seed is None else f"{method}:{seed}"
    costs = resumed.costs(method_id)
    assert costs["physical_completed_group_evaluations"] == len(resumed.cache)
    assert costs["physical_group_attempts"] == len(resumed.cache) + 1
    assert costs["cache_reuses"] == 0
    n = len(resumed_calls)
    resumed.run(method, seed)
    assert len(resumed_calls) == n
    for changed in (replace(cfg, max_group_size=3), replace(cfg, max_group_evaluations=15)):
        with pytest.raises(ValueError, match="Checkpoint"):
            AdaptiveSearch(changed, pool, score, tmp_path, "sim")
    with pytest.raises(ValueError, match="Checkpoint"):
        AdaptiveSearch(cfg, list(reversed(pool)), score, tmp_path, "sim")
    state = json.loads((tmp_path / "checkpoint.json").read_text())
    state.pop("version")
    (tmp_path / "checkpoint.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="Checkpoint"):
        AdaptiveSearch(cfg, pool, score, tmp_path, "sim")


class CapacityMock(FirmwareMock):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.mask = (1 << size)-1

    def write(self, data):
        cmd = json.loads(data)
        if cmd["cmd"] == "capabilities":
            self.commands.append(cmd)
            self.emit(dict(event="capabilities", seq=cmd["seq"], protocol_version=1,
                           dynamic_group=True, max_faults=self.size, max_line_bytes=4096, image_count=2))
        else:
            super().write(data)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 32])
def test_protocol_full_partial_and_nonapplication(size):
    mock = CapacityMock(size)
    client = DynamicClient(mock, __import__("riftv.config", fromlist=["SerialConfig"]).SerialConfig())
    client.required_max_faults = size
    client.handshake()
    client.run_golden()
    group = faults(size)
    row = client.run_image(group, 0)
    assert row["applied_mask"] == (1 << size)-1
    assert targeted_metrics([row], 1, 8, size)["full_application"] == 1
    mock.mask = 1 if size > 1 else 0
    row = client.run_image(group, 0)
    metrics = targeted_metrics([row], 1, 8, size)
    assert metrics["full_application"] == 0 and metrics["target_successes"] == 0
    assert metrics["partial_application"] == int(size > 1)
    mock.mask = 0
    assert client.run_image(group, 0)["applied_mask"] == 0
    mock.reset_on_run = True
    assert client.run_image(group, 0)["status"] == "crash"
    assert client.run_image(group, 0)["group_id"] == row["group_id"]
    command = dict(cmd="set_group", seq=2147483647, group_id=268435455,
                   faults=[dict(op=31, slot=254, slots=255, reg=30, bit=i) for i in range(size)])
    assert len(json.dumps(command).encode()) < MAX_LINE_BYTES


def test_capacity_negotiation_and_no_truncation():
    mock = CapacityMock(2)
    client = DynamicClient(mock, __import__("riftv.config", fromlist=["SerialConfig"]).SerialConfig())
    client.required_max_faults = 5
    with pytest.raises(ProtocolError, match="Incompatible"):
        client.handshake()
    client.required_max_faults = 1
    client.handshake()
    with pytest.raises(ProtocolError, match="capacity"):
        client.set_group(faults(3))

def test_campaign_incomplete_reference_is_not_an_optimum(adaptive_fixture, tmp_path):
    from riftv.adaptive_campaign import AdaptiveCampaign
    from test_adaptive_campaign import CampaignMock
    import pandas as pd
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.exhaustive.max_group_evaluations = 2
    out = tmp_path / "incomplete"
    campaign = AdaptiveCampaign(cfg, out, DynamicClient(CampaignMock(cfg), cfg.serial))
    campaign.search()
    comparison = json.loads((out / "comparison.json").read_text())
    frozen = json.loads((out / "best_group.json").read_text())
    assert not comparison["exhaustive_complete"]
    assert comparison["method_costs"]["beam"]["budget"] == 3
    assert comparison["method_costs"]["exhaustive"]["budget"] == 2
    assert "exhaustive" not in frozen["selected"]
    curve = pd.read_csv(out / "score_vs_evaluations.csv")
    assert curve["asr_gap_to_complete_reference"].isna().all()
    assert (out / "anytime_asr.svg").read_text().startswith("<svg")
    assert curve.groupby("method").logical_evaluations.max().to_dict() == {
        "beam": 3, "exhaustive": 2, "random:42": 3}


def test_campaign_rejects_insufficient_capacity_before_golden(adaptive_fixture, tmp_path):
    from riftv.adaptive_campaign import AdaptiveCampaign
    from test_adaptive_campaign import CampaignMock
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.max_group_size = 5
    cfg.adaptive.max_group_evaluations = 36
    mock = CampaignMock(cfg)
    campaign = AdaptiveCampaign(cfg, tmp_path / "capacity", DynamicClient(mock, cfg.serial))
    with pytest.raises(ProtocolError, match="Incompatible"):
        campaign.search()
    assert not any(c["cmd"] == "run_golden" for c in mock.commands)


def test_builder_rejects_capacity_override(adaptive_fixture, tmp_path):
    from riftv.builder import _generate_ini
    cfg, _, _ = adaptive_fixture
    cfg.firmware.extra_build_flags = ["-DMULTI_FI_MAX_COUNT=2"]
    with pytest.raises(ValueError, match="adaptive.max_group_size"):
        _generate_ini(cfg, tmp_path, "registerfi")


@pytest.mark.parametrize("options", [
    {"domain": "unknown"}, {"domain": "reduced_pool"},
    {"domain": "reduced_pool", "pool_size": True},
    {"pool_size": 3}, {"max_group_evaluations": 0}, {"enabled": "yes"},
])
def test_exhaustive_yaml_validation(adaptive_fixture, options):
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.exhaustive = ExhaustiveConfig(**options)
    with pytest.raises(ValueError):
        cfg.adaptive.validate(cfg.campaign)
