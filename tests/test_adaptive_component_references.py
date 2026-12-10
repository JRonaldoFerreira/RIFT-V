"""Selection and resume when crash limits censor an individual reference."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from riftv.adaptive_comparison import freeze_representatives
from riftv.adaptive_compatibility import (COMPONENT_REFERENCE_BEFORE, COMPONENT_REFERENCE_AFTER,
                                         component_reference_compatible_context)
from riftv.adaptive_campaign import AdaptiveCampaign
from riftv.adaptive_protocol import DynamicClient
from riftv.adaptive_search import RegisterFault, group_id, signature
from riftv.adaptive_sfi import sha256
from riftv.adaptive_storage import atomic_write_json, context_digest
from riftv.adaptive_workflow import run_workflow
from riftv.config import AdaptiveConfig
from test_adaptive_workflow import UnifiedMock, setup


def selection_fixture(mixed=False):
    a, b, c = [RegisterFault(3, 0, 1, 16, bit) for bit in range(3)]
    if mixed:
        c = RegisterFault(6, 0, 1, 16, 2)
    groups = [(a,), (b,), (c,), (a, c), (b, c)]
    values = [.9, .8, .2, 1., .7]
    cache = {signature(g): dict(faults=[asdict(f) for f in g], group_size=len(g), group_id=group_id(g),
              asr_integral=v, preservation_integral=1., availability=1., evaluation_completed=g != (a,),
              stop_reason="max_recoveries_per_group" if g == (a,) else None) for g, v in zip(groups, values)}
    cfg = AdaptiveConfig(max_group_size=2, combination_domain="mixed" if mixed else "intra_operator")
    return SimpleNamespace(cache=cache, methods={"diverse": list(cache), "random:42": list(cache)}, cfg=cfg), groups


@pytest.mark.parametrize("mixed", [False, True])
def test_best_comparable_combination_replaces_winner_with_censored_component(mixed):
    search, groups = selection_fixture(mixed)
    before = copy.deepcopy(search.cache)
    excluded = []
    selected = freeze_representatives(search, excluded)
    assert selected["best_single"]["asr_integral"] == .8
    for method in search.methods:
        assert selected[f"{method}_size_2"] == search.cache[signature(groups[-1])]
        if mixed:
            assert selected[f"{method}:inter_operator_size_2"] == selected[f"{method}_size_2"]
    assert excluded[0]["signature"] == signature(groups[-2])
    assert excluded[0]["components"][0]["stop_reason"] == "max_recoveries_per_group"
    assert search.cache == before


@pytest.mark.parametrize("missing", [False, True])
def test_no_comparable_combination_keeps_individuals_and_records_exclusion(missing):
    search, groups = selection_fixture()
    del search.cache[signature(groups[-1])]
    if missing:
        del search.cache[signature(groups[0])]
    search.methods = {"diverse": list(search.cache)}
    excluded = []
    selected = freeze_representatives(search, excluded)
    assert "diverse_size_2" not in selected
    assert "diverse_size_1" in selected
    assert excluded[0]["components"][0]["reason"] == ("missing" if missing else "incomplete")


def test_no_complete_individual_reference_still_stops_validation():
    search, _ = selection_fixture()
    for score in search.cache.values():
        if score["group_size"] == 1:
            score["evaluation_completed"] = False
    with pytest.raises(ValueError, match="No complete individual reference"):
        freeze_representatives(search)


def compatibility_fixture(tmp_path):
    previous = dict(config={"seed": 42}, firmware_hash="same", golden_identity=[[0, 1, 1]],
                    host_code_sha256={name: hashes[0] for name, hashes in COMPONENT_REFERENCE_BEFORE.items()})
    previous["context"] = context_digest(previous)
    current = {name: copy.deepcopy(value) for name, value in previous.items() if name != "context"}
    current["host_code_sha256"] = {name: hashes[0] for name, hashes in COMPONENT_REFERENCE_AFTER.items()}
    atomic_write_json(tmp_path / "checkpoint.json", {"context": previous["context"]})
    return current, previous


def test_exact_patch_preserves_context_and_subsequent_frozen_resume(tmp_path):
    current, previous = compatibility_fixture(tmp_path)
    compatible = component_reference_compatible_context(current, previous, tmp_path)
    assert context_digest(compatible) == previous["context"]
    previous["component_reference_compatibility"] = {
        "patch": "complete-component-references-v1", "runtime_host_code_sha256": current["host_code_sha256"]}
    (tmp_path / "selection_frozen.json").write_text("{}")
    assert context_digest(component_reference_compatible_context(current, previous, tmp_path)) == previous["context"]


@pytest.mark.parametrize("change", ["config", "firmware_hash", "golden_identity", "unlisted_host",
                                    "checkpoint", "frozen", "validation", "recorded_runtime"])
def test_patch_compatibility_rejects_other_changes_and_prior_selection(tmp_path, change):
    current, previous = compatibility_fixture(tmp_path)
    if change in ("config", "firmware_hash", "golden_identity"):
        current[change] = "different"
    elif change == "unlisted_host":
        current["host_code_sha256"]["adaptive_campaign.py"] = "unreviewed change"
    elif change == "checkpoint":
        atomic_write_json(tmp_path / "checkpoint.json", {"context": "different"})
    elif change in ("frozen", "validation"):
        (tmp_path / ("selection_frozen.json" if change == "frozen" else "evaluation_started.json")).write_text("{}")
    else:
        previous["component_reference_compatibility"] = {
            "patch": "complete-component-references-v1", "runtime_host_code_sha256": {}}
    assert component_reference_compatible_context(current, previous, tmp_path) is current


@pytest.mark.parametrize("name", list(COMPONENT_REFERENCE_AFTER))
def test_allowlisted_runtime_matches_actual_source(name):
    assert sha256(Path(__file__).resolve().parents[1] / "riftv" / name) in COMPONENT_REFERENCE_AFTER[name]


def test_committed_search_resumes_after_patch_without_repeating_search(adaptive_fixture, tmp_path, monkeypatch):
    cfg, _, _ = adaptive_fixture
    mock = setup(cfg, tmp_path)
    output = tmp_path / "resume"
    def interrupted_selection(*args):
        raise ValueError("original selection failure")
    with monkeypatch.context() as patch:
        patch.setattr("riftv.adaptive_comparison.freeze_representatives", interrupted_selection)
        with pytest.raises(ValueError, match="original selection failure"):
            run_workflow(cfg, output, DynamicClient(mock, cfg.serial))
    audit = output / "audit"
    manifest = json.loads((audit / "manifest.json").read_text())
    original_context = manifest["context"]
    current = {name: manifest[name] for name in (
        "experiment_protocol", "yaml_sha256", "config", "split", "validation_dataset", "firmware_hash",
        "capabilities", "source", "model_sha256", "campaign", "configured_firmware", "host_code_sha256", "golden_identity")}
    current["host_code_sha256"] = {**current["host_code_sha256"],
        **{name: values[0] for name, values in COMPONENT_REFERENCE_BEFORE.items()}}
    manifest.update(current, context=context_digest(current))
    assert manifest["context"] != original_context
    checkpoint = json.loads((audit / "checkpoint.json").read_text())
    checkpoint["context"] = manifest["context"]
    atomic_write_json(audit / "manifest.json", manifest)
    atomic_write_json(audit / "checkpoint.json", checkpoint)
    before = (audit / "observations.jsonl").read_bytes()
    protocol_lines = len((audit / "protocol.jsonl").read_text().splitlines())
    run_workflow(cfg, output, DynamicClient(mock, cfg.serial))
    assert json.loads((audit / "checkpoint.json").read_text())["cache"] == checkpoint["cache"]
    assert (audit / "observations.jsonl").read_bytes().startswith(before)
    events = [json.loads(s) for s in (audit / "protocol.jsonl").read_text().splitlines()[protocol_lines:]]
    assert not any(e.get("cmd") == "run_dynamic" and e.get("workflow_phase") == "search" for e in events)
    updated = json.loads((audit / "manifest.json").read_text())
    assert updated["context"] == manifest["context"] and "component_reference_compatibility" in updated
    frozen = (audit / "best_group.json").read_bytes()
    run_workflow(cfg, output, DynamicClient(mock, cfg.serial))
    assert (audit / "best_group.json").read_bytes() == frozen


def test_censored_component_does_not_abort_workflow_and_exclusions_reach_report(adaptive_fixture, tmp_path, monkeypatch):
    cfg, _, _ = adaptive_fixture
    setup(cfg, tmp_path)

    class CensoredComponentMock(UnifiedMock):
        crash_current = False

        def write(self, data):
            command = json.loads(data)
            if command["cmd"] == "run_dynamic" and self.crash_current:
                self.current = command
                self.commands.append(command)
                self.boot += 1
                self.group = None
                self.emit(dict(event="boot"))
                return
            super().write(data)

    original = AdaptiveCampaign._evaluate
    mock = CensoredComponentMock(cfg)
    def evaluate(campaign, group, phase="search"):
        mock.crash_current = phase == "search" and len(group) == 1 and group[0].bit == 6
        try:
            return original(campaign, group, phase)
        finally:
            mock.crash_current = False
    monkeypatch.setattr(AdaptiveCampaign, "_evaluate", evaluate)
    output = tmp_path / "censored"
    run_workflow(cfg, output, DynamicClient(mock, cfg.serial))
    frozen = json.loads((output / "audit/best_group.json").read_text())
    assert len(frozen["excluded_component_references"]) == 1
    assert all(s["group_size"] == 1 for s in frozen["selected"].values())
    manifest = json.loads((output / "experiment_manifest.json").read_text())
    assert manifest["validation_complete"]
    assert manifest["excluded_component_references"] == frozen["excluded_component_references"]
    assert "referências individuais incompletas" in (output / "scientific_report.md").read_text(encoding="utf-8")
