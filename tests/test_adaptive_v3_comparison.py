from dataclasses import replace
import json
from pathlib import Path

import pytest

from riftv.adaptive_comparison import cardinality_report, component_image_effects
from riftv.adaptive_search import AdaptiveSearch, RegisterFault, signature
from riftv.adaptive_validation import prepare_validation, validation_data, load_arrays, image_hash
from riftv.config import AdaptiveConfig
from test_adaptive_multilevel import faults, score
from test_independent_validation import enable


def test_exact_k_vs_up_to_k_and_shared_baseline(tmp_path):
    cfg = AdaptiveConfig(max_group_size=2, max_group_evaluations=10)
    search = AdaptiveSearch(cfg, faults(4), lambda g: score(g, .8 if len(g)==1 else .2), tmp_path, "fair")
    search.run("beam")
    search.run("diverse")
    search.run("random", 42)
    rows = cardinality_report(search)
    for method in ("beam", "diverse", "random:42"):
        exact = next(r for r in rows if r["method"] == method and r["k"] == 2 and r["scope"] == "exactly_k")
        upto = next(r for r in rows if r["method"] == method and r["k"] == 2 and r["scope"] == "at_most_k")
        assert exact["asr_integral"] == .2 and exact["group_size"] == 2
        assert upto["asr_integral"] == upto["best_single_asr"] == .8 and upto["group_size"] == 1
        assert exact["logical_budget"] == 10


def test_prior_validation_excluded_by_ids_and_pixels(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    pool = enable(cfg, tmp_path, source=3, controls=4)
    examined = cfg.adaptive.validation.subset_npz
    first, _, ids = load_arrays(examined)
    cfg.adaptive.validation = replace(cfg.adaptive.validation, subset_npz=str(tmp_path / "new.npz"),
        previously_examined_npz=[examined])
    prepare_validation(cfg, pool, "synthetic")
    second, _, new_ids, manifest = validation_data(cfg)
    assert set(ids).isdisjoint(new_ids)
    assert set(map(image_hash, first)).isdisjoint(map(image_hash, second))
    assert manifest["previously_examined"][0]["sha256"]
    cfg.adaptive.validation.previously_examined_npz = []
    with pytest.raises(ValueError, match="provenance"):
        validation_data(cfg)


def test_per_image_amplification_attenuation_and_partial():
    a, b = faults(2)
    scores = {"a": {"faults": [a.__dict__], "evaluation_id": "a"},
              "b": {"faults": [b.__dict__], "evaluation_id": "b"},
              "group": {"faults": [a.__dict__, b.__dict__], "evaluation_id": "g"}}
    observations = []
    for image, (pa, pb, pg, mask) in enumerate([(1,1,8,3), (8,1,1,3), (1,1,8,1)]):
        for eid, pred, applied in (("a",pa,1),("b",pb,1),("g",pg,mask)):
            observations.append(dict(image_id=image, label=1, golden_pred_class=1, status="ok",
                                     evaluation_id=eid, pred_class=pred, applied_mask=applied))
    rows = component_image_effects(scores, observations, 1, 8)
    assert [r["effect"] for r in rows] == ["amplification", "attenuation", "unavailable_or_partial"]


def test_revised_method_rejects_historical_validation(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    enable(cfg, tmp_path)
    path = Path(cfg.adaptive.validation.subset_npz).with_suffix(".manifest.json")
    manifest = json.loads(path.read_text())
    manifest["schema_version"] = 2
    path.write_text(json.dumps(manifest))
    validation_data(cfg)  # Legacy artifact inspection remains compatible.
    cfg.adaptive.search_methods = ["beam", "diverse"]
    with pytest.raises(ValueError, match="previous methodology"):
        validation_data(cfg)
