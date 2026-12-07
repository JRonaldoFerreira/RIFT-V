"""Methodological regressions with deterministic software doubles, never HIL."""
from dataclasses import replace
import json

import pandas as pd
import pytest

from riftv.adaptive_search import (AdaptiveSearch, GroupDomain, RegisterFault,
                                   canonical_group, diverse_seed_rows, signature)
from riftv.adaptive_sfi import sha256
from riftv.adaptive_comparison import freeze_representatives
from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.adaptive_workflow import run_workflow
from riftv.config import AdaptiveConfig
from test_adaptive_multilevel import score, faults
from test_adaptive_workflow import UnifiedMock, setup


def test_mixed_union_exact_counts_unranking_and_safety():
    pool = faults(4, 3) + faults(4, 6)
    mixed = GroupDomain(pool, 4, "mixed")
    expected = set(GroupDomain(pool, 4).groups()) | set(GroupDomain(pool, 2, "inter_operator").groups())
    assert mixed.counts == {1: 8, 2: 28, 3: 8, 4: 2}
    assert set(mixed.groups()) == expected
    assert [mixed.at(i, 1) for i in range(mixed.total)] == list(mixed.groups())
    assert set(mixed.random_groups(1337)) == set(mixed.groups(2))
    for group in mixed.groups():
        canonical_group(group, "mixed")
    with pytest.raises(ValueError, match="at most two"):
        canonical_group((pool[0], pool[1], pool[-1]), "mixed")
    with pytest.raises(ValueError, match="same operator and slot"):
        canonical_group((pool[0], replace(pool[1], slots=3, slot=1)), "mixed")
    for reg in (0, 1, 2):
        with pytest.raises(ValueError):
            RegisterFault(3, 0, 1, reg, 1)


def test_pool_reserves_rare_behaviours_before_filling_architectural_contexts():
    ranking = [dict(fault=dict(op=op, slot=0, slots=1, reg=reg, bit=bit),
                    asr_integral=0., preservation_integral=1.)
               for op in (0, 3, 6, 12, 14) for reg in (4, 5, 9, 10, 16) for bit in range(8)]
    ranking[0].update(asr_integral=.8, preservation_integral=.5)
    ranking[-1].update(asr_integral=.1, preservation_integral=1.)
    ranking[-2].update(preservation_integral=.1)
    selected = diverse_seed_rows(ranking, 25, 1337)
    assert len(selected) == 25 and selected[0] is ranking[0]
    assert {("directed" if r["asr_integral"] else "zero", r["preservation_integral"] >= .8)
            for r in selected} == {("directed", True), ("directed", False), ("zero", True), ("zero", False)}
    assert {r["fault"]["op"] for r in selected} == {0, 3, 6, 12, 14}
    assert selected == diverse_seed_rows(ranking, 25, 1337)


def test_mixed_diverse_pair_quota_and_resume_are_bounded(tmp_path):
    pool = faults(4, 3) + faults(4, 6)
    cfg = AdaptiveConfig(max_group_size=4, max_group_evaluations=24, combination_domain="mixed",
                         same_operator_and_slot=False)
    calls = []
    def interrupt(group):
        if len(calls) == 12:
            raise InterruptedError("during mixed pair quota")
        calls.append(signature(group))
        return score(group, 0.)
    first = AdaptiveSearch(cfg, pool, interrupt, tmp_path / "resume", "mixed")
    with pytest.raises(InterruptedError):
        first.run("diverse")
    resumed = AdaptiveSearch(cfg, pool, lambda g: score(g, 0.), tmp_path / "resume", "mixed")
    resumed.run("diverse")
    clean = AdaptiveSearch(cfg, pool, lambda g: score(g, 0.), tmp_path / "clean", "mixed")
    clean.run("diverse")
    assert resumed.methods == clean.methods and resumed.levels == clean.levels
    assert len(resumed.methods["diverse"]) == 24
    pairs = [s for s in resumed.cache.values() if s["group_size"] == 2]
    assert {s["combination_domain"] for s in pairs} == {"intra_operator", "inter_operator"}
    selected = freeze_representatives(resumed)
    for domain in ("intra_operator", "inter_operator"):
        assert f"diverse:{domain}_size_2" in selected
    assert all(signature([RegisterFault(**f)]) in resumed.cache for s in selected.values() for f in s["faults"])


class MethodologyMock(UnifiedMock):
    partial_distributed = False
    residual_vector = False

    def write(self, data):
        command = json.loads(data)
        if command["cmd"] == "set_diagnostics":
            self.current = command
            self.commands.append(command)
            self.emit(dict(event="diagnostics_ack", seq=command["seq"], output_vector=command["output_vector"]))
            return
        if command["cmd"] == "set_group":
            self.distributed = command.get("domain") == "inter_operator"
        super().write(data)

    def emit(self, row):
        row = dict(row)
        if row.get("event") == "capabilities":
            row.update(inter_operator_pairs=1, injection_state_version=2, output_vector=1)
        if row.get("event") == "result":
            pred = row["pred_class"]
            vector = [100 if i == pred else -128 for i in range(10)]
            if row.get("phase") == "golden" and self.residual_vector and sum(c["cmd"] == "run_golden" for c in self.commands) > 1:
                vector[pred] = 99
            row.update(output_int8=vector, output_scale=1/256, output_zero_point=-128, delay_us=50)
            if self.partial_distributed and getattr(self, "distributed", False) and self.current["cmd"] == "run_dynamic":
                row["applied_mask"] = 1
        super().emit(row)


def methodology_fixture(cfg, source, tmp_path):
    setup(cfg, tmp_path)
    for name in ("classified_results.csv", "results.csv"):
        frame = pd.read_csv(source / name)
        extra = frame.copy()
        extra["operator_index"] = 6
        extra["fault_id"] += 2
        extra["bit_index"] += 2
        pd.concat([frame, extra]).to_csv(source / name, index=False)
    selected = pd.read_csv(source / "selected_register_faults.csv")
    extra = selected.copy()
    extra["op_index"] = 6
    extra["fault_id"] += 2
    extra["bit_index"] += 2
    pd.concat([selected, extra]).to_csv(source / "selected_register_faults.csv", index=False)
    path = source / "run_manifest.json"
    manifest = json.loads(path.read_text())
    for key, name in (("classified_results_sha256", "classified_results.csv"), ("results_sha256", "results.csv"),
                      ("selected_faults_sha256", "selected_register_faults.csv")):
        manifest[key] = sha256(source / name)
    manifest["selected_faults_count"] = 4
    path.write_text(json.dumps(manifest))
    a = cfg.adaptive
    a.combination_domain, a.same_operator_and_slot = "mixed", False
    a.candidate_pool_size, a.max_group_evaluations = 4, 10
    a.pool_policy, a.output_vector = "stratified", True
    a.workflow.diagnostic_faults = 3
    a.workflow.temporal_slot_count = 3
    a.workflow.temporal_faults = 2
    a.workflow.temporal_images_per_arm = 1
    return MethodologyMock(cfg)


def test_workflow_mixed_temporal_vectors_freeze_and_cost(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    mock = methodology_fixture(cfg, source, tmp_path)
    out = tmp_path / "methodology"
    run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    audit = out / "audit"
    gate = json.loads((audit / "diagnostics/session_0001/gate.json").read_text())
    assert gate["passed"] and gate["trials"] == 24 and gate["distributed_trials"] == 4
    temporal = json.loads((audit / "diagnostics/session_0001/temporal_plan.json").read_text())
    assert temporal["faulted_inferences"] == 16 and not temporal["used_for_selection"]
    frame = pd.read_csv(audit / "diagnostics/session_0001/temporal_summary.csv")
    assert set(zip(frame.slot, frame.slots)) == {(0, 1), (0, 3), (1, 3), (2, 3)}
    frozen = json.loads((audit / "best_group.json").read_text())["selected"]
    assert all(f["slots"] == 1 for s in frozen.values() for f in s["faults"])
    domains = pd.read_csv(out / "domain_comparison.csv")
    assert len(domains) == 4 and set(domains.combination_domain) == {"intra_operator", "inter_operator"}
    vectors = pd.read_csv(out / "output_summary.csv")
    assert set(vectors.phase) == {"search", "validation"} and (vectors.output_paired_observations > 0).all()
    assert "top1_output_delta_mean" in vectors
    manifest = json.loads((out / "experiment_manifest.json").read_text())
    assert manifest["cost"]["faulted_inferences_dispatched"] == sum(c["cmd"] == "run_dynamic" for c in mock.commands)
    assert manifest["cost"]["unique_search_configurations"] == 10
    # All selections are frozen before the very first independent golden pass.
    assert manifest["validation_used_for_selection"] is False
    first_val = next(i for i, c in enumerate(mock.commands) if c["cmd"] == "run_golden" and c.get("image_start") == 4)
    assert all(c.get("img", 0) < 4 for c in mock.commands[:first_val])
    before = (audit / "best_group.json").read_bytes()
    run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    assert (audit / "best_group.json").read_bytes() == before


@pytest.mark.parametrize("failure", ["partial_distributed", "residual_vector"])
def test_expanded_gate_blocks_unsafe_search(adaptive_fixture, tmp_path, failure):
    cfg, source, _ = adaptive_fixture
    mock = methodology_fixture(cfg, source, tmp_path)
    setattr(mock, failure, True)
    out = tmp_path / failure
    with pytest.raises(ProtocolError, match="Consistency gate failed"):
        run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    assert not (out / "audit/checkpoint.json").exists()
    assert not any(c.get("img", 0) >= 4 for c in mock.commands)


def test_within_path_variability_is_recorded_without_inventing_a_bug(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    methodology_fixture(cfg, source, tmp_path)

    class VariableMock(MethodologyMock):
        def emit(self, row):
            row = dict(row)
            if row.get("event") == "result" and getattr(self, "current", {}).get("cmd") == "run_dynamic":
                if not hasattr(self, "counts"):
                    self.counts = {}
                key = (row["group_id"], row["image_id"], self.current.get("injection_path", "dynamic"))
                number = self.counts.get(key, 0)
                self.counts[key] = number + 1
                if number % 2:
                    row["pred_class"] = 2
            super().emit(row)

    out = tmp_path / "variable"
    run_workflow(cfg, out, DynamicClient(VariableMock(cfg), cfg.serial))
    gate = json.loads((out / "audit/diagnostics/session_0001/gate.json").read_text())
    assert gate["passed"] and gate["within_path_variable_cases"]


@pytest.mark.parametrize("field,value", [("diagnostic_faults", 0), ("temporal_slot_count", 6),
                                       ("temporal_images_per_arm", True)])
def test_diagnostic_budgets_reject_unbounded_config(field, value):
    cfg = AdaptiveConfig()
    setattr(cfg.workflow, field, value)
    with pytest.raises(ValueError):
        cfg.workflow.validate()
