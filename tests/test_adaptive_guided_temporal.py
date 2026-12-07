"""Neural guidance and actual multi-slot search; deterministic software evidence."""
from dataclasses import asdict, replace
import json

import pandas as pd
import pytest

from riftv.adaptive_comparison import freeze_representatives
from riftv.adaptive_protocol import DynamicClient
from riftv.adaptive_search import (AdaptiveSearch, GroupDomain, RegisterFault, selection_key,
                                   signature, temporal_search_pool, validate_search_budget)
from riftv.adaptive_sfi import import_sfi, split_images
from riftv.adaptive_workflow import experiment_plan, run_workflow
from riftv.config import AdaptiveConfig, AdaptiveWorkflowConfig
from riftv.output_metrics import targeted_output_metrics
from riftv.scientific_report import generate_report
from riftv.targeted_metrics import targeted_metrics
from test_adaptive_methodology import methodology_fixture
from test_adaptive_multilevel import faults, score


def paired_row(target_value=-100, **extra):
    golden = [-128] * 10
    golden[1], golden[8] = 100, -120
    faulted = golden.copy()
    faulted[8] = target_value
    return dict(label=1, golden_pred_class=1, pred_class=1, status="ok", applied_mask=1,
                dispatched=True, golden_output_int8=golden, output_int8=faulted,
                golden_output_scale=1/256, output_scale=1/256,
                golden_output_zero_point=-128, output_zero_point=-128, **extra)


def test_directed_margin_detects_progress_at_zero_asr_without_rewarding_damage():
    good = paired_row(-80)  # Class stays 1, target becomes more competitive.
    wrong = paired_row(-128)  # Output changed, moving away from target.
    assert targeted_metrics([good], 1, 8, 1)["asr_integral"] == 0
    assert good["pred_class"] == wrong["pred_class"] == 1
    assert targeted_output_metrics([good], 1, 8, 1)["target_margin_gain_integral"] == 40/256
    assert targeted_output_metrics([wrong], 1, 8, 1)["target_margin_gain_integral"] == -8/256
    # Controls, golden-incorrect sources, partial/unapplied and failures cannot
    # inflate the source signal. Failures still consume its integral denominator.
    rows = [good, {**good, "label": 0, "golden_pred_class": 0},
            {**good, "golden_pred_class": 2}, {**good, "status": "crash"},
            {**good, "applied_mask": 0}, {**good, "status": "not_executed", "dispatched": False}]
    actual = targeted_output_metrics(rows, 1, 8, 1)
    assert actual == dict(target_margin_gain_integral=10/256, target_margin_source_pairs=1,
                          target_margin_source_attempts=4)
    with pytest.raises(ValueError, match="paired"):
        targeted_output_metrics([{k: v for k, v in good.items() if k != "golden_output_int8"}], 1, 8, 1)
    with pytest.raises(ValueError, match="quantization"):
        targeted_output_metrics([{**good, "output_scale": 1/128}], 1, 8, 1)


def test_neural_signal_changes_beam_and_frozen_profile_while_asr_stays_primary(tmp_path):
    pool = faults(8)
    cfg = AdaptiveConfig(max_group_size=3, max_group_evaluations=20, diverse_beam_width=2,
                         output_vector=True, selection_policy="asr_preservation_target_margin")
    def evaluate(group):
        return {**score(group, 0.), "target_margin_gain_integral": max(f.bit for f in group)/256}
    guided = AdaptiveSearch(cfg, pool, evaluate, tmp_path / "guided", "guided")
    guided.run("diverse")
    legacy = AdaptiveSearch(replace(cfg, selection_policy="asr_then_preservation"), pool,
                            evaluate, tmp_path / "legacy", "legacy")
    legacy.run("diverse")
    assert guided.levels["diverse"]["1"][0] == signature((pool[-1],))
    assert legacy.levels["diverse"]["1"][0] == signature((pool[0],))
    assert freeze_representatives(guided)["best_single"]["faults"] == [asdict(pool[-1])]
    base = {**score(pool, .5), "group_size": 2, "target_margin_gain_integral": 0.}
    assert selection_key({**base, "target_margin_gain_integral": 100.}, cfg) < selection_key(
        {**base, "asr_integral": .6, "target_margin_gain_integral": -100.}, cfg)
    assert selection_key({**base, "target_margin_gain_integral": 100.}, cfg) < selection_key(
        {**base, "preservation_integral": 1.1, "target_margin_gain_integral": -100.}, cfg)
    with pytest.raises(ValueError, match="finite"):
        selection_key({**base, "target_margin_gain_integral": float("nan")}, cfg)
    censored = {**base, "evaluation_completed": False, "asr_lower_bound": 1.}
    assert selection_key(censored, cfg) < selection_key(base, cfg)


def temporal_config(**kwargs):
    return AdaptiveConfig(max_group_size=4, max_group_evaluations=90,
        combination_domain="mixed", same_operator_and_slot=False,
        workflow=AdaptiveWorkflowConfig(enabled=True, temporal_search_enabled=True,
                                        temporal_slot_count=3, temporal_faults=8), **kwargs)


def test_temporal_pool_preserves_namespaces_supports_four_flips_and_fixed_budget(tmp_path):
    base = faults(12, 3) + faults(13, 6)
    cfg = temporal_config()
    pool = temporal_search_pool(cfg, base)
    assert len(pool) == 49 and pool[:25] == base
    assert temporal_search_pool(cfg, pool) == pool
    domain = GroupDomain(pool, 4, "mixed")
    validate_search_budget(cfg, domain)
    assert len({(f.op, f.slot, f.slots) for f in pool if f.slots == 3}) == 6
    for op in (3, 6):
        for slot in range(3):
            assert sum(all(f.op == op and f.slot == slot and f.slots == 3 for f in g)
                       for g in domain.groups(4)) == 1
    assert signature([base[0]]) != signature([replace(base[0], slot=1, slots=3)])
    calls = []
    def evaluate(group):
        calls.append(signature(group))
        return score(group, float(any(f.slots == 3 for f in group)))
    search = AdaptiveSearch(cfg, pool, evaluate, tmp_path, "temporal")
    search.run("diverse")
    search.run("random", 1337)
    for keys in search.methods.values():
        assert len(keys) == 90
        assert all(signature([f]) in keys for f in pool)
        assert any(search.cache[k]["group_size"] > 1 and any(f["slots"] == 3 for f in search.cache[k]["faults"]) for k in keys)
    assert len(calls) <= 131  # 90 + 90, sharing the 49 mandatory individuals.
    frozen = freeze_representatives(search)
    assert any(f["slots"] == 3 for s in frozen.values() for f in s["faults"])
    too_small = replace(cfg, max_group_evaluations=49)
    with pytest.raises(ValueError, match="at least"):
        validate_search_budget(too_small, domain)


def test_expanded_search_resumes_without_changing_proposals_or_neural_scores(tmp_path):
    cfg = temporal_config(output_vector=True, selection_policy="asr_preservation_target_margin")
    pool = temporal_search_pool(cfg, faults(4, 3) + faults(4, 6))
    def evaluate(group):
        return {**score(group, 0.), "target_margin_gain_integral": sum(f.slot for f in group)/256}
    count = 0
    def interrupted(group):
        nonlocal count
        count += 1
        if count == 38:
            raise InterruptedError("synthetic temporal interruption")
        return evaluate(group)
    first = AdaptiveSearch(cfg, pool, interrupted, tmp_path / "resume", "same")
    with pytest.raises(InterruptedError):
        first.run("diverse")
    resumed = AdaptiveSearch(cfg, pool, evaluate, tmp_path / "resume", "same")
    resumed.run("diverse")
    clean = AdaptiveSearch(cfg, pool, evaluate, tmp_path / "clean", "same")
    clean.run("diverse")
    assert resumed.methods == clean.methods and resumed.levels == clean.levels and resumed.cache == clean.cache
    changed = replace(cfg, selection_policy="asr_then_preservation")
    with pytest.raises(ValueError, match="differs"):
        AdaptiveSearch(changed, pool, evaluate, tmp_path / "resume", "same")


def test_full_workflow_uses_temporal_candidates_and_neural_scores_before_freeze(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    mock = methodology_fixture(cfg, source, tmp_path)
    cfg.adaptive.selection_policy = "asr_preservation_target_margin"
    cfg.adaptive.workflow.temporal_search_enabled = True
    cfg.adaptive.max_group_evaluations = 22
    # SFI has no vectors. It remains a proposal source, with honest provenance.
    base = import_sfi(cfg, tmp_path / "preflight", split_images(cfg))
    plan = experiment_plan(cfg, base, split_images(cfg))
    assert plan["temporal_search_enabled"] and plan["pool_size"] == 10
    assert plan["temporal_faulted_inferences_per_session_upper_bound"] == 0
    out = tmp_path / "guided_temporal"
    run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    audit = out / "audit"
    checkpoint = json.loads((audit / "checkpoint.json").read_text())
    for keys in checkpoint["methods"].values():
        assert len(keys) == 22
        assert any(checkpoint["cache"][key]["group_size"] > 1
                   and any(f["slots"] == 3 for f in checkpoint["cache"][key]["faults"]) for key in keys)
    assert all("target_margin_gain_integral" in s for s in checkpoint["cache"].values())
    temporal = json.loads((audit / "temporal_search_pool.json").read_text())
    assert temporal["used_for_selection"] and temporal["additional_singletons"] == 6
    assert not list(audit.glob("diagnostics/session_*/temporal_observations.jsonl"))
    summary = pd.read_csv(out / "temporal_search_summary.csv")
    assert ((summary.flips > 1) & summary.uses_new_slots).any()
    manifest = json.loads((out / "experiment_manifest.json").read_text())
    assert manifest["neural_guidance"] and manifest["validation_used_for_selection"] is False
    assert manifest["cost"]["faulted_inferences_dispatched"] == sum(c["cmd"] == "run_dynamic" for c in mock.commands)
    frozen, state = (audit / "best_group.json").read_bytes(), (audit / "checkpoint.json").read_bytes()
    run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    assert (audit / "best_group.json").read_bytes() == frozen and (audit / "checkpoint.json").read_bytes() == state
    # Scientific regeneration verifies the neural evidence, not just ASR counts.
    path = audit / "observations.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    row = next(r for r in rows if r["label"] == cfg.adaptive.source_class)
    row["output_int8"][cfg.adaptive.target_class] -= 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="neural score/observation"):
        generate_report(out)


def test_guidance_and_temporal_flags_fail_explicitly_when_incompatible(adaptive_fixture):
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.selection_policy = "asr_preservation_target_margin"
    with pytest.raises(ValueError, match="output_vector"):
        cfg.adaptive.validate(cfg.campaign)
    w = AdaptiveWorkflowConfig(temporal_search_enabled=True)
    with pytest.raises(ValueError, match="Temporal search requires"):
        w.validate()
    w = AdaptiveWorkflowConfig(enabled=True, temporal_search_enabled="yes", temporal_slot_count=3)
    with pytest.raises(ValueError, match="booleans"):
        w.validate()
