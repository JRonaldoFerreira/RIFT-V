"""Declarative seed quotas and audit consistency, using synthetic observations only."""
from collections import Counter
import json

import pandas as pd
import pytest
import yaml

from riftv.adaptive_search import RegisterFault, diverse_seed_rows
from riftv.adaptive_sfi import _select_seed_rows, import_sfi, sha256, split_images
from riftv.config import AdaptiveConfig, load_config


FRACTIONS = (0.0, 0.25, 0.40, 0.50, 0.75, 1.0)
# Explicit expectations include odd/even pools and nonintegral products.
QUOTAS = [(size, fraction, exploration)
          for size, counts in ((1, (0, 1, 1, 1, 1, 1)),
                               (2, (0, 1, 1, 1, 2, 2)),
                               (5, (0, 2, 2, 3, 4, 5)),
                               (12, (0, 3, 5, 6, 9, 12)),
                               (25, (0, 7, 10, 13, 19, 25)),
                               (26, (0, 7, 11, 13, 20, 26)))
          for fraction, exploration in zip(FRACTIONS, counts)]


def candidates(count=96):
    return [dict(fault=dict(op=(3, 6, 12)[i // 32], slot=0, slots=1,
                           reg=16 if i % 2 else 9, bit=i % 32),
                 asr_integral=0.0, preservation_integral=1.0 if i % 3 else 0.1)
            for i in range(count)]


def coordinates(rows):
    return [RegisterFault(**r["fault"]) for r in rows]


def assert_audit_matches_rows(selected, ranking, audit):
    actual = coordinates(selected)
    assert len(actual) == len(set(actual))
    assert actual == coordinates(audit["selected_seeds"])
    exploit_prefix = set(coordinates(ranking[:audit["requested_exploitation_seeds"]]))
    expected = ["exploitation" if f in exploit_prefix else "exploration" for f in actual]
    assert [r["category"] for r in audit["selected_seeds"]] == expected
    counts = Counter(expected)
    assert audit["exploitation_seeds"] == counts["exploitation"]
    assert audit["exploration_seeds"] == counts["exploration"]
    assert audit["effective_pool_size"] == len(actual) == sum(counts.values())
    fraction = counts["exploration"] / len(actual) if actual else None
    assert audit["effective_exploration_fraction"] == fraction
    assert audit["rounding_rule"] == "ceil(candidate_pool_size * exploration_fraction)"
    assert audit["requested_exploitation_seeds"] + audit["requested_exploration_seeds"] == audit["requested_pool_size"]


@pytest.mark.parametrize("policy", ["legacy", "stratified"])
@pytest.mark.parametrize("balanced", [False, True])
@pytest.mark.parametrize("size,fraction,exploration", QUOTAS)
def test_shared_quotas_and_categories(policy, balanced, size, fraction, exploration):
    cfg = AdaptiveConfig(candidate_pool_size=size, exploration_fraction=fraction, pool_policy=policy)
    ranking = candidates()
    selected, audit = _select_seed_rows(ranking, cfg, balanced)
    assert cfg.seed_quotas() == (size - exploration, exploration)
    assert_audit_matches_rows(selected, ranking, audit)
    assert selected[:size - exploration] == ranking[:size - exploration]
    assert audit["exploration_seeds"] == exploration
    assert audit["exploitation_seeds"] == size - exploration
    assert audit["quotas_met"] and audit["pool_policy"] == policy
    assert audit["exploration_fraction"] == fraction
    assert (selected, audit) == _select_seed_rows(ranking, cfg, balanced)


@pytest.mark.parametrize("policy", ["legacy", "stratified"])
@pytest.mark.parametrize("fraction", FRACTIONS)
@pytest.mark.parametrize("available", [0, 1, 6, 18, 24])
def test_shortage_keeps_requested_quotas_and_reports_actual_counts(policy, fraction, available):
    cfg = AdaptiveConfig(candidate_pool_size=25, exploration_fraction=fraction, pool_policy=policy)
    ranking = candidates(available)
    selected, audit = _select_seed_rows(ranking, cfg)
    assert_audit_matches_rows(selected, ranking, audit)
    assert len(selected) == available
    assert audit["requested_pool_size"] == 25
    assert audit["exploitation_seeds"] == min(cfg.seed_quotas()[0], available)
    assert audit["quotas_met"] is False
    assert "insufficient_eligible_candidates" in {d["reason"] for d in audit["deviations"]}


@pytest.mark.parametrize("policy", ["legacy", "stratified"])
@pytest.mark.parametrize("invalid", [-0.01, 1.01, float("nan"), float("inf"), -float("inf"),
                                   True, False, "0.25", None, [], {}])
def test_invalid_fraction_rejected_by_yaml_and_quota_calculation(adaptive_fixture, tmp_path, policy, invalid):
    _, _, raw = adaptive_fixture
    raw["adaptive"].update(pool_policy=policy, exploration_fraction=invalid)
    path = tmp_path / "invalid_fraction.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="exploration_fraction"):
        load_config(path)
    with pytest.raises(ValueError, match="exploration_fraction"):
        AdaptiveConfig(exploration_fraction=invalid).seed_quotas()


def test_stratified_seed_changes_sampling_and_zero_quota_selects_nothing():
    ranking = candidates()
    cfg = AdaptiveConfig(candidate_pool_size=25, pool_policy="stratified", exploration_fraction=0.4)
    first, _ = _select_seed_rows(ranking, cfg)
    cfg.seed += 1
    second, _ = _select_seed_rows(ranking, cfg)
    assert first[:15] == second[:15] == ranking[:15]
    assert first[15:] != second[15:]
    assert diverse_seed_rows(ranking, 0, 1337) == []


def test_legacy_pair_fallback_conflict_is_audited_without_duplicate_coordinates():
    ranking = candidates(4)
    for row, op in zip(ranking, (3, 6, 12, 3)):
        row["fault"]["op"] = op
    cfg = AdaptiveConfig(candidate_pool_size=3, exploration_fraction=0.0)
    selected, audit = _select_seed_rows(ranking, cfg, balanced=True)
    assert_audit_matches_rows(selected, ranking, audit)
    assert len(selected) == 3
    assert Counter(r["fault"]["op"] for r in selected)[3] == 2
    assert audit["requested_exploration_seeds"] == 0 and audit["exploration_seeds"] == 1
    assert audit["exploitation_seeds"] == 2 and not audit["quotas_met"]
    assert audit["deviations"][0]["reason"] == "legacy_balanced_compatible_pair_reservation"


@pytest.fixture
def synthetic_source(adaptive_fixture):
    cfg, source, raw = adaptive_fixture
    base = pd.read_csv(source / "classified_results.csv").query("fault_id == 6")
    records = []
    for bit in range(32):
        rows = base.copy()
        rows["fault_id"], rows["bit_index"] = bit, bit
        records.append(rows)
    for name in ("classified_results.csv", "results.csv"):
        pd.concat(records, ignore_index=True).to_csv(source / name, index=False)
    pd.DataFrame([dict(fault_id=bit, op_index=3, time_slot_index=0, time_slot_count=1,
                       register_id=16, bit_index=bit) for bit in range(32)]).to_csv(
                           source / "selected_register_faults.csv", index=False)
    manifest_path = source / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(selected_faults_count=32,
                    selected_faults_sha256=sha256(source / "selected_register_faults.csv"),
                    results_sha256=sha256(source / "results.csv"),
                    classified_results_sha256=sha256(source / "classified_results.csv"))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return cfg, source, raw


@pytest.mark.parametrize("policy", ["legacy", "stratified"])
@pytest.mark.parametrize("fraction", FRACTIONS)
@pytest.mark.parametrize("size", [4, 25, 40])
def test_yaml_import_and_written_manifest_agree(synthetic_source, tmp_path, policy, fraction, size):
    _, source, raw = synthetic_source
    raw["adaptive"].update(pool_policy=policy, exploration_fraction=fraction, candidate_pool_size=size)
    path = tmp_path / "seed_config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path)
    before = (source / "run_manifest.json").read_bytes()
    out = tmp_path / "audit"
    pool = import_sfi(cfg, out, split_images(cfg))
    report = json.loads((out / "sfi_source_manifest.json").read_text(encoding="utf-8"))
    ranking = json.loads((out / "sfi_ranking.json").read_text(encoding="utf-8"))
    selected = [{"fault": f} for f in report["selection"]["selected_faults"]]
    assert_audit_matches_rows(selected, ranking, report["selection"])
    assert pool == coordinates(selected)
    assert report["selection"]["requested_pool_size"] == size
    assert report["counts"]["candidate_selected"] == report["retained_seeds"] == min(size, 32)
    assert (source / "run_manifest.json").read_bytes() == before
    assert report["search_ready"]


@pytest.mark.parametrize("policy", ["legacy", "stratified"])
def test_empty_eligible_pool_still_writes_zero_counts_and_blocks_search(adaptive_fixture, tmp_path, policy):
    cfg, source, _ = adaptive_fixture
    cfg.adaptive.pool_policy = policy
    csv = source / "classified_results.csv"
    rows = pd.read_csv(csv)
    rows["injection_status"] = "missed"
    rows.to_csv(csv, index=False)
    path = source / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["classified_results_sha256"] = sha256(csv)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "audit"
    with pytest.raises(ValueError, match="No eligible"):
        import_sfi(cfg, out, split_images(cfg))
    audit = json.loads((out / "sfi_source_manifest.json").read_text(encoding="utf-8"))
    assert_audit_matches_rows([], [], audit["selection"])
    assert not audit["search_ready"]
