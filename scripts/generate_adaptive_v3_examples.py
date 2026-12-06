"""Generate local examples from the audited 7->1 development campaign. No UART."""
from copy import deepcopy
from pathlib import Path
import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    original = yaml.safe_load((root / "configs/generated_search_validation_v2/adaptive_7_to_1.yaml").read_text())
    original["adaptive"].update(search_methods=["beam", "diverse"], diverse_beam_width=8,
                                pool_policy="legacy", output_vector=True, combination_domain="intra_operator")
    original["adaptive"]["validation"] = {"enabled": False}
    original["adaptive_progress"] = {"mode": "plain", "interval_s": 5}
    original["adaptive"].pop("search_image_ids", None)  # All 400 development images.
    variants = {"original_vs_diverse": deepcopy(original), "reduced_exhaustive": deepcopy(original),
                "inter_operator_pairs": deepcopy(original), "stratified_pool": deepcopy(original),
                "confirmatory": deepcopy(original), "injection_diagnostic": deepcopy(original)}
    variants["reduced_exhaustive"]["adaptive"].update(max_group_size=2, max_group_evaluations=36,
        exhaustive={"enabled": True, "domain": "reduced_pool", "pool_size": 8, "max_group_evaluations": 36})
    variants["inter_operator_pairs"]["adaptive"].update(combination_domain="inter_operator",
        same_operator_and_slot=False, max_group_size=2)
    variants["stratified_pool"]["adaptive"]["pool_policy"] = "stratified"
    variants["injection_diagnostic"]["adaptive"].update(max_group_size=2, output_vector=False)
    variants["confirmatory"]["adaptive"]["validation"] = dict(enabled=True,
        subset_npz=str(root / "models/mnist_validation_v3_unseen_7.npz"), source_samples=100,
        control_samples=100, seed=20261206, stratify_controls=True,
        previously_examined_npz=[str(root / f"models/mnist_balanced_discovery_v2_validation_source_{s}.npz") for s in (3, 4, 7)])
    out = root / "configs/adaptive_v3"
    out.mkdir(parents=True, exist_ok=True)
    for name, raw in variants.items():
        raw["experiment"]["name"] = f"adaptive_v3_{name}"
        raw["output"]["dir"] = str(root / f"runs/adaptive_v3_{name}")
        (out / f"{name}.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    print(f"Wrote {len(variants)} YAML examples to {out}")


if __name__ == "__main__":
    main()
