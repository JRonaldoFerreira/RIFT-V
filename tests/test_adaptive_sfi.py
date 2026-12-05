import json

import pandas as pd
import pytest
import yaml

from riftv.adaptive_sfi import import_sfi, sha256, split_images
from riftv.config import load_config


def test_audit_traces_all_discovery_rows_and_preserves_counts(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    split = split_images(cfg)
    pool = import_sfi(cfg, tmp_path / "audit", split)
    assert [f.bit for f in pool] == [6, 7]
    ranking = json.loads((tmp_path / "audit/sfi_ranking.json").read_text())
    assert ranking[0]["asr_integral"] == 1
    assert ranking[0]["source_attempts"] == 2
    assert {r["image_id"] for r in ranking[0]["source_rows"]} == {0, 1, 2, 3}
    assert ranking[0]["source_rows"][0]["csv_line"] == 2
    audit = json.loads((tmp_path / "audit/sfi_source_manifest.json").read_text())
    assert audit["counts"]["unused_discovery_rows"] == 0
    assert audit["search_ready"]


def test_legacy_missing_hashes_audits_but_blocks_search(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    manifest = source / "run_manifest.json"
    data = json.loads(manifest.read_text())
    data.pop("firmware_sha256")
    manifest.write_text(json.dumps(data))
    out = tmp_path / "audit"
    assert import_sfi(cfg, out, split_images(cfg), strict=False)
    with pytest.raises(ValueError, match="firmware_sha256"):
        import_sfi(cfg, out, split_images(cfg))
    assert not json.loads((out / "sfi_source_manifest.json").read_text())["search_ready"]


def test_control_proven_zero_asr_seed_is_retained(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    csv = source / "classified_results.csv"
    rows = pd.read_csv(csv)
    rows.loc[(rows.bit_index == 6) & (rows.label == 1), "injection_status"] = "missed"
    rows.to_csv(csv, index=False)
    manifest_path = source / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["classified_results_sha256"] = sha256(csv)
    manifest_path.write_text(json.dumps(manifest))
    pool = import_sfi(cfg, tmp_path / "audit", split_images(cfg))
    assert {fault.bit for fault in pool} == {6, 7}
    ranking = json.loads((tmp_path / "audit/sfi_ranking.json").read_text())
    assert next(row for row in ranking if row["fault"]["bit"] == 6)["target_successes"] == 0


def test_incomplete_conventional_source_blocks_search(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    csv = source / "classified_results.csv"
    pd.read_csv(csv).iloc[:-1].to_csv(csv, index=False)
    manifest_path = source / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["classified_results_sha256"] = sha256(csv)
    manifest_path.write_text(json.dumps(manifest))
    out = tmp_path / "audit"
    with pytest.raises(ValueError, match="Incomplete conventional SFI"):
        import_sfi(cfg, out, split_images(cfg))
    assert not json.loads((out / "sfi_source_manifest.json").read_text())["search_ready"]


@pytest.mark.parametrize("registers", [["a7", "sp"], ["gp"], ["ra"], "all"])
def test_directed_discovery_excludes_structural_registers(adaptive_fixture, tmp_path, registers):
    _, _, raw = adaptive_fixture
    raw["campaign"]["register"]["registers"] = registers
    path = tmp_path / "invalid_registers.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="explicit register list"):
        load_config(path)


def test_missing_golden_missing_csv_and_hash_mismatch(adaptive_fixture, tmp_path):
    cfg, source, _ = adaptive_fixture
    manifest = source / "run_manifest.json"
    data = json.loads(manifest.read_text())
    data["model_sha256"] = "b" * 64
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="model_sha256"):
        import_sfi(cfg, tmp_path / "audit", split_images(cfg))
    data["model_sha256"] = sha256(cfg.tflite_path)
    csv = source / "classified_results.csv"
    pd.read_csv(csv).drop(columns=["golden_pred_class_ref"]).to_csv(csv, index=False)
    data["classified_results_sha256"] = sha256(csv)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="golden"):
        import_sfi(cfg, tmp_path / "audit", split_images(cfg))
    # A raw CSV with conflicting golden phases must not pick the last value.
    rows = pd.read_csv(csv)
    refs = pd.DataFrame([dict(event="result", phase="golden", mode="golden", fault_model="none",
                              fault_id=-1, image_id=0, label=1, pred_class=p, status="ok") for p in [1, 8]])
    pd.concat([refs, rows], ignore_index=True).to_csv(csv, index=False)
    data["classified_results_sha256"] = sha256(csv)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Contradictory golden"):
        import_sfi(cfg, tmp_path / "audit", split_images(cfg))
    csv.unlink()
    with pytest.raises(FileNotFoundError, match="conventional"):
        import_sfi(cfg, tmp_path / "audit", split_images(cfg))


@pytest.mark.parametrize("change", [
    {"search_image_ids": [0, 0]}, {"max_group_size": 33}, {"require_initial_sfi": False},
    {"same_operator_and_slot": False}, {"require_full_application": False}, {"beam_width": 0},
])
def test_invalid_adaptive_yaml(adaptive_fixture, tmp_path, change):
    _, _, raw = adaptive_fixture
    raw["adaptive"].update(change)
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)
