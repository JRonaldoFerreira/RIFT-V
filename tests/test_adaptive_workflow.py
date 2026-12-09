"""Unified orchestration and scientific reporting. All device responses simulated."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.adaptive_search import RegisterFault, GroupDomain
from riftv.adaptive_storage import atomic_write_json
from riftv.adaptive_workflow import configure_exclusions, experiment_plan, prepare_workflow, run_workflow
from riftv.config import AdaptiveWorkflowConfig, load_config
from riftv.scientific_report import generate_report, _test, _holm
from test_independent_validation import enable, ValidationMock


class UnifiedMock(ValidationMock):
    mismatch = False
    partial = False
    interrupt_validation = False

    def write(self, data):
        self.current = json.loads(data)
        if self.interrupt_validation and self.current["cmd"] == "run_dynamic" and self.current["img"] >= 4:
            self.interrupt_validation = False
            raise ProtocolError("synthetic validation interruption")
        super().write(data)

    def emit(self, row):
        row = dict(row)
        if row.get("event") == "capabilities":
            row["injection_equivalence"] = 1
        if row.get("event") == "result" and getattr(self, "current", {}).get("cmd") == "run_dynamic":
            row["injection_path"] = self.current.get("injection_path", "dynamic")
            if self.mismatch and row["injection_path"] == "static_single":
                row["pred_class"] = 2
            if self.partial and row["injection_path"] == "static_single":
                row["applied_mask"] = 0
        super().emit(row)


def setup(cfg, tmp_path, source_samples=3):
    cfg.adaptive.workflow = AdaptiveWorkflowConfig(enabled=True, diagnostic_repetitions=2)
    cfg.adaptive.exhaustive.enabled = False
    cfg.adaptive.search_methods = ["diverse"]
    cfg.adaptive.crash_policy.enabled = True
    enable(cfg, tmp_path, source=source_samples)
    configure_exclusions(cfg)
    return UnifiedMock(cfg)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_full_flow_freezes_before_validation_and_regenerates_offline(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    mock = setup(cfg, tmp_path)
    out = tmp_path / "unified"
    before = {p: p.read_bytes() for p in source.iterdir()}
    result = run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    assert result.name == "scientific_report.md"
    expected = {"scientific_report.md", "summary.csv", "individual_vs_combination.csv",
                "independent_validation.csv", "experiment_manifest.json", "asr_by_flips.svg",
                "preservation_by_flips.svg", "search_vs_validation.svg", "asr_vs_preservation.svg",
                "cost_by_strategy.svg", "audit"}
    assert {p.name for p in out.iterdir()} == expected
    assert all(p.read_bytes() == data for p, data in before.items())
    report = result.read_text(encoding="utf-8")
    assert "sem resultado de hardware" in report
    assert "não foi observado ganho global positivo" in report
    assert "ganho local" in report and "pontos percentuais" in report
    summary = read_csv(out / "summary.csv")
    assert {r["scope"] for r in summary} == {"exactly_k", "at_most_k"}
    assert {r["method"] for r in summary} == {"diverse", "random:42"}
    assert all(float(r["independent_asr"]) == 1 for r in summary)
    independent = read_csv(out / "independent_validation.csv")
    assert all(int(r["target_successes"]) == 3 and int(r["source_attempts"]) == 3 for r in independent)
    assert all(int(r["preserved"]) == 4 and int(r["control_attempts"]) == 4 for r in independent)
    manifest = json.loads((out / "experiment_manifest.json").read_text())
    assert manifest["validation_used_for_selection"] is False
    assert manifest["validation_complete"] and not manifest["hil_executed"]
    assert manifest["cost"]["faulted_inferences_dispatched"] == 8 + 12 + 21
    assert manifest["cost"]["unique_search_configurations"] == 3
    assert manifest["cost"]["unique_validation_configurations"] == 3
    assert sum(r["inferences_dispatched"] for r in manifest["cost"]["per_strategy"]) == 12
    # Report generation sends no commands and is deterministic for scientific CSVs.
    commands = len(mock.commands)
    csvs = {p.name: p.read_bytes() for p in out.glob("*.csv")}
    assert generate_report(out) == result
    assert len(mock.commands) == commands
    assert all((out / name).read_bytes() == value for name, value in csvs.items())
    with pytest.raises(ValueError, match="already exposed"):
        run_workflow(cfg, tmp_path / "another_selection", DynamicClient(mock, cfg.serial))
    assert len(mock.commands) == commands


def test_positive_asr_and_negative_preservation_are_reported_separately(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    setup(cfg, tmp_path, source_samples=12)

    class TradeoffMock(UnifiedMock):
        def emit(self, row):
            row = dict(row)
            if row.get("event") == "result" and getattr(self, "current", {}).get("cmd") == "run_dynamic":
                pair = row["applied_mask"] == 3
                row["pred_class"] = (8 if pair else 1) if row["label"] == 1 else ((row["label"] + 1) % 10 if pair else row["label"])
            super().emit(row)

    mock = TradeoffMock(cfg)
    out = tmp_path / "tradeoff"
    run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    gains = [r for r in read_csv(out / "individual_vs_combination.csv") if r["phase"] == "validation"]
    assert all(float(r["global_asr_gain"]) == 1 and float(r["local_asr_gain"]) == 1 for r in gains)
    assert all(float(r["preservation_difference"]) == -1 for r in gains)
    assert all(r["global_positive_supported"] == r["local_positive_supported"] == "True" for r in gains)
    assert "reduções = 1" in (out / "scientific_report.md").read_text(encoding="utf-8")
    assert "correção de Holm: 1" in (out / "scientific_report.md").read_text(encoding="utf-8")


def test_unreachable_cardinalities_are_explicit_and_at_most_uses_search_only(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    setup(cfg, tmp_path)
    cfg.adaptive.max_group_size = 4

    class CapacityMock(UnifiedMock):
        def emit(self, row):
            row = dict(row)
            if row.get("event") == "capabilities":
                row["max_faults"] = 4
            super().emit(row)

    out = tmp_path / "unreachable"
    run_workflow(cfg, out, DynamicClient(CapacityMock(cfg), cfg.serial))
    summary = read_csv(out / "summary.csv")
    missing = [r for r in summary if r["scope"] == "exactly_k" and int(r["k"]) > 2]
    assert len(missing) == 4
    assert all(r["selection_status"] == "no_complete_configuration" and r["independent_asr"] == "" for r in missing)
    assert all(int(r["flips"]) <= 2 for r in summary if r["scope"] == "at_most_k")
    assert "sem configuração completa avaliada" in (out / "scientific_report.md").read_text(encoding="utf-8")


def test_offline_preparation_audits_existing_sfi_and_protects_started_run(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    setup(cfg, tmp_path)
    before = {p: p.read_bytes() for p in source.iterdir()}
    audit = tmp_path / "preflight/audit"
    plan = prepare_workflow(cfg, audit)
    assert plan["search_unique_groups_upper_bound"] == 3
    assert (audit / "experiment_plan.json").exists()
    assert all(p.read_bytes() == content for p, content in before.items())
    (audit / "checkpoint.json").write_text("{}")
    with pytest.raises(ValueError, match="already started"):
        prepare_workflow(cfg, audit)


@pytest.mark.parametrize("failure", ["mismatch", "partial"])
def test_essential_diagnostic_halts_before_search(adaptive_fixture, tmp_path, failure):
    cfg, _, _ = adaptive_fixture
    mock = setup(cfg, tmp_path)
    setattr(mock, failure, True)
    out = tmp_path / failure
    with pytest.raises(ProtocolError, match="Consistency gate failed"):
        run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    assert not (out / "audit/checkpoint.json").exists()
    assert not (out / "audit/best_group.json").exists()
    assert not any(c["cmd"] == "run_dynamic" and c["img"] >= 4 for c in mock.commands)
    assert not json.loads((out / "audit/diagnostics/session_0001/gate.json").read_text())["passed"]


def test_old_firmware_capability_error_is_preserved_and_halts(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    setup(cfg, tmp_path)
    out = tmp_path / "old_firmware"
    mock = ValidationMock(cfg)  # no injection_equivalence capability
    with pytest.raises(ValueError, match="diagnostic-capable firmware"):
        run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    gate = json.loads((out / "audit/diagnostics/session_0001/gate.json").read_text())
    assert not gate["passed"] and "diagnostic-capable firmware" in gate["error"]
    assert not (out / "audit/checkpoint.json").exists()
    assert not any(c["cmd"] == "run_dynamic" for c in mock.commands)


def test_resume_validation_never_returns_to_search_and_context_changes_fail(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    mock = setup(cfg, tmp_path)
    mock.interrupt_validation = True
    out = tmp_path / "resume"
    with pytest.raises(ProtocolError, match="synthetic validation"):
        run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    frozen = (out / "audit/best_group.json").read_bytes()
    checkpoint = (out / "audit/checkpoint.json").read_bytes()
    assert (out / "audit/evaluation_started.json").exists()
    run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    assert (out / "audit/best_group.json").read_bytes() == frozen
    assert (out / "audit/checkpoint.json").read_bytes() == checkpoint
    assert (out / "audit/diagnostics/session_0002/gate.json").exists()
    cfg.adaptive.max_group_evaluations += 1
    before = len([c for c in mock.commands if c["cmd"] == "run_dynamic"])
    with pytest.raises(ValueError, match="context changed"):
        run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    assert len([c for c in mock.commands if c["cmd"] == "run_dynamic"]) == before


def test_report_rejects_tampered_freeze_or_committed_counts(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    mock = setup(cfg, tmp_path)
    out = tmp_path / "tamper"
    run_workflow(cfg, out, DynamicClient(mock, cfg.serial))
    path = out / "audit/best_group.json"
    original = path.read_bytes()
    frozen = json.loads(original)
    frozen["selected"]["best_single"]["target_successes"] += 1
    atomic_write_json(path, frozen)
    with pytest.raises(ValueError, match="integrity"):
        generate_report(out)
    path.write_bytes(original)
    observation = out / "audit/observations.jsonl"
    data = [json.loads(line) for line in observation.read_text().splitlines()]
    data[0]["pred_class"] = 0
    observation.write_text("\n".join(json.dumps(r) for r in data) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="score/observation mismatch"):
        generate_report(out)


def test_strongest_asr_single_is_not_lowered_by_feasibility():
    from types import SimpleNamespace
    from riftv.adaptive_comparison import freeze_representatives
    a, b = RegisterFault(3, 0, 1, 16, 1), RegisterFault(3, 0, 1, 16, 2)
    def score(fault, asr, feasible, group_id):
        return dict(faults=[asdict(fault)], group_size=1, asr_integral=asr,
                    preservation_integral=.5, availability=.8, constraints_satisfied=feasible, group_id=group_id)
    search = SimpleNamespace(cache={"a": score(a, .8, False, 1), "b": score(b, .6, True, 2)},
                             methods={"diverse": ["a", "b"]}, cfg=SimpleNamespace(max_group_size=1))
    assert freeze_representatives(search)["best_single"]["asr_integral"] == .8


def test_pair_statistics_failures_multiplicity_and_small_samples():
    base = [dict(image_id=i, label=1, golden_pred_class=1, status="ok", pred_class=1, applied_mask=1, _size=1) for i in range(100)]
    group = [{**r, "pred_class": 8, "applied_mask": 3, "_size": 2} for r in base]
    tests = {"strong": _test(base, group, 1, 8), "tie": _test(base, base, 1, 8)}
    _holm(tests)
    assert tests["strong"]["positive_supported"] and not tests["tie"]["positive_supported"]
    assert _test(base[:4], group[:4], 1, 8)["p"] is None
    assert _test(base, [{**r, "status": "crash"} for r in group], 1, 8)["delta"] == 0
    assert _test(base, [{**r, "applied_mask": 1} for r in group], 1, 8)["delta"] == 0
    assert _test(base, [{**r, "status": "not_executed"} for r in group], 1, 8)["p"] is None


def test_automatic_exclusions_and_budgeted_reference(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    setup(cfg, tmp_path)
    prior = tmp_path / "older_validation.npz"
    np.savez(prior, images=np.zeros((1, 28, 28, 1)), labels=[0], test_indices=[999])
    configure_exclusions(cfg)
    assert str(prior) in cfg.adaptive.validation.previously_examined_npz
    assert str(cfg.resolve_path(cfg.adaptive.validation.subset_npz)) not in cfg.adaptive.validation.previously_examined_npz
    pool = [RegisterFault(3, 0, 1, 16, bit) for bit in (1, 2)]
    cfg.adaptive.exhaustive.enabled = True
    cfg.adaptive.exhaustive.max_group_evaluations = 2
    with pytest.raises(ValueError, match="exceeds"):
        experiment_plan(cfg, pool, {"search": [0, 1, 2, 3]})
    cfg.adaptive.exhaustive.max_group_evaluations = 3
    plan = experiment_plan(cfg, pool, {"search": [0, 1, 2, 3]})
    assert plan["search_unique_groups_upper_bound"] == 3
    assert plan["logical_group_budgets"]["exhaustive"] == 3


def test_main_yaml_defaults_and_cli_routing(monkeypatch, tmp_path):
    from riftv.cli import main
    repo = Path(__file__).resolve().parents[1]
    path = repo / "configs/adaptive_experiment.yaml"
    cfg = load_config(path)
    assert cfg.adaptive.workflow.enabled and cfg.adaptive.search_methods == ["diverse"]
    assert cfg.adaptive.random_seeds == [1337] and not cfg.adaptive.exhaustive.enabled
    direction = f"{cfg.adaptive.source_class}_to_{cfg.adaptive.target_class}"
    assert cfg.resolve_path(cfg.adaptive.validation.subset_npz).name == f"mnist_guided_temporal_validation_{direction}.npz"
    assert cfg.resolve_output_dir().name == f"adaptive_guided_temporal_{direction}"
    assert cfg.adaptive.exploration_fraction == 0.25
    assert cfg.adaptive.seed_quotas() == (18, 7)
    assert cfg.adaptive.pool_policy == "stratified" and cfg.adaptive.output_vector
    assert cfg.adaptive.combination_domain == "mixed" and not cfg.adaptive.same_operator_and_slot
    assert cfg.adaptive.workflow.diagnostic_faults == cfg.adaptive.workflow.temporal_slot_count == 3
    assert cfg.adaptive.workflow.temporal_search_enabled and cfg.adaptive.workflow.temporal_faults == 8
    assert cfg.adaptive.selection_policy == "asr_preservation_target_margin"
    called = []
    monkeypatch.setattr("riftv.adaptive_workflow.execute_steps", lambda cfg, out, steps, args, progress: called.append((out, steps)))
    monkeypatch.setattr(sys, "argv", ["riftv", str(path), "--step", "adaptive-run", "--run-dir", str(tmp_path)])
    main()
    assert called == [(tmp_path.resolve(), {"adaptive-run"})]
    assert not (tmp_path / "adaptive_progress.log").exists()
    assert (tmp_path / "audit/adaptive_progress.log").exists()


@pytest.mark.parametrize("changes", [dict(validation={"enabled": False}), dict(max_group_size=5),
    dict(search_methods=["beam", "diverse"]), dict(random_seeds=[1, 2]), dict(stop_policy="target_asr")])
def test_unified_config_rejects_scope_or_budget_drift(adaptive_fixture, tmp_path, changes):
    _, _, raw = adaptive_fixture
    raw["adaptive"].update(workflow={"enabled": True}, validation={"enabled": True, "subset_npz": "new.npz"},
                           crash_policy={"enabled": True})
    raw["adaptive"].update(changes)
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)
