"""Comparable exact-k/at-most-k summaries and image-wise component effects."""
from pathlib import Path
import json

import pandas as pd

from riftv.adaptive_search import RegisterFault, signature, group_domain, neural_selection_value
from riftv.targeted_metrics import full_application


def freeze_representatives(search, excluded_components=None):
    """Only development scores choose profiles; strongest ASR single is explicit.

    Feasibility constraints still guide search, but cannot lower the reported
    global individual reference to manufacture a combinatorial advantage.
    A complete combination also needs complete individual references for its
    local comparison. Censored components do not invalidate other candidates.
    """
    complete = {k: v for k, v in search.cache.items() if v.get("evaluation_completed", True)}
    singles = {signature(RegisterFault(**f) for f in s["faults"]): s
               for s in complete.values() if s["group_size"] == 1}
    eligible = {}
    for key, candidate in complete.items():
        missing = []
        for fault in candidate["faults"]:
            part = signature([RegisterFault(**fault)])
            if part not in singles:
                missing.append({"signature": part, "fault": fault,
                    "reason": "incomplete" if part in search.cache else "missing",
                    "stop_reason": search.cache.get(part, {}).get("stop_reason")})
        if missing:
            if excluded_components is not None:
                excluded_components.append({"signature": key, "group_id": candidate["group_id"],
                    "group_size": candidate["group_size"], "reason": "incomplete_individual_references",
                    "methods": [name for name, keys in search.methods.items() if key in keys],
                    "components": missing})
        else:
            eligible[key] = candidate
    def best(keys):
        return max((eligible[k] for k in keys if k in eligible),
                   key=lambda s: (s["asr_integral"], s["preservation_integral"],
                                  *neural_selection_value(s, search.cfg),
                                  s["availability"], -s["group_id"]), default=None)
    single = best(k for k in eligible if eligible[k]["group_size"] == 1)
    if single is None:
        raise ValueError("No complete individual reference; independent validation cannot start.")
    selected = {"best_single": single}
    for method, keys in search.methods.items():
        for size in range(1, search.cfg.max_group_size + 1):
            winner = best(k for k in keys if search.cache[k]["group_size"] == size)
            if winner is not None:
                selected[f"{method}_size_{size}"] = winner
        if getattr(search.cfg, "combination_domain", "intra_operator") == "mixed":
            for domain in ("intra_operator", "inter_operator"):
                winner = best(k for k in keys if eligible.get(k, {}).get("group_size") == 2
                              and group_domain(RegisterFault(**f) for f in eligible[k]["faults"]) == domain)
                if winner is not None:
                    selected[f"{method}:{domain}_size_2"] = winner
    frozen = {signature(RegisterFault(**f) for f in s["faults"]) for s in selected.values()}
    for score in list(selected.values()):
        for fault in score["faults"]:
            key = signature([RegisterFault(**fault)])
            if key not in singles:
                raise ValueError("A selected group's individual component was not completely evaluated.")
            if key not in frozen:
                selected[f"component_{len(frozen)}"] = singles[key]
                frozen.add(key)
    return selected


def cardinality_report(search):
    singles = [k for k in search.cache if search.cache[k]["group_size"] == 1
               and search.cache[k].get("evaluation_completed", True)]
    baseline = search.cache[search._best(singles)[0]] if singles else None
    rows = []
    for method, keys in search.methods.items():
        for k in range(1, search.cfg.max_group_size + 1):
            for scope in ("exactly_k", "at_most_k"):
                eligible = [key for key in keys if (search.cache[key]["group_size"] == k if scope == "exactly_k"
                            else search.cache[key]["group_size"] <= k)
                            and search.cache[key].get("evaluation_completed", True)]
                winner = search.cache[search._best(eligible)[0]] if eligible else None
                row = {"method": method, "k": k, "scope": scope,
                       "combination_domain": search.cfg.combination_domain,
                       "best_single_asr": baseline["asr_integral"] if baseline else None,
                       "logical_budget": search.budget(method), "evaluated_in_scope": len(eligible),
                       "valid_exact_k_groups": search.domain.counts.get(k, 0),
                       "exact_k_evaluated": sum(search.cache[key]["group_size"] == k for key in keys)}
                row["exact_k_search_coverage"] = (row["exact_k_evaluated"] / row["valid_exact_k_groups"]
                                                  if row["valid_exact_k_groups"] else None)
                if winner:
                    row.update({key: winner.get(key) for key in ("group_size", "group_id", "asr_integral",
                        "preservation_integral", "availability", "application_coverage", "constraints_satisfied",
                        "output_l1_int8_mean", "output_l2_dequantized_mean", "output_changed_same_class_rate", "class_changed_rate")})
                    row["signature"] = signature(RegisterFault(**f) for f in winner["faults"])
                rows.append(row)
    return rows


def component_image_effects(scores, observations, source, target):
    """Pair committed images only; missing/partial applications stay explicit."""
    singles = {signature(RegisterFault(**f) for f in score["faults"]): score
               for score in scores.values() if len(score["faults"]) == 1}
    def index(score):
        return {r["image_id"]: r for r in observations if r.get("evaluation_id") == score.get("evaluation_id")}
    rows = []
    for method, score in scores.items():
        if len(score["faults"]) < 2:
            continue
        parts = [singles.get(signature([RegisterFault(**fault)])) for fault in score["faults"]]
        if any(part is None for part in parts):
            continue
        indices = [index(part) for part in parts]
        for image, group in sorted(index(score).items()):
            if group.get("label") != source or group.get("golden_pred_class") != source:
                continue
            individuals = [idx.get(image) for idx in indices]
            valid = (group.get("status") == "ok" and full_application(group, len(parts)) and
                     all(r is not None and r.get("status") == "ok" and full_application(r, 1) for r in individuals))
            category = "unavailable_or_partial"
            if valid:
                combined = group["pred_class"] == target
                successes = [r["pred_class"] == target for r in individuals]
                category = ("amplification" if combined and not any(successes) else
                            "attenuation" if not combined and any(successes) else
                            "shared_success" if combined else "shared_failure")
            rows.append({"method": method, "image_id": image, "effect": category,
                         "component_predictions": [r.get("pred_class") if r else None for r in individuals],
                         "combined_prediction": group.get("pred_class"),
                         "interpretation": "descriptive paired effect; no causal synergy claim"})
    return rows


def plan_comparison(cfg, output):
    from riftv.adaptive_sfi import import_sfi, split_images
    from riftv.adaptive_search import GroupDomain, comparison_pool
    from riftv.adaptive_storage import atomic_write_json
    output = Path(output)
    split = split_images(cfg)
    pool = import_sfi(cfg, output, split)
    domain = GroupDomain(comparison_pool(cfg.adaptive, pool), cfg.adaptive.max_group_size,
                         cfg.adaptive.combination_domain)
    methods = [*cfg.adaptive.search_methods, *(f"random:{s}" for s in cfg.adaptive.random_seeds)]
    budgets = {m: min(domain.total, cfg.adaptive.max_group_evaluations) for m in methods}
    if cfg.adaptive.exhaustive.enabled:
        budgets["exhaustive"] = min(domain.total, cfg.adaptive.exhaustive.max_group_evaluations)
    logical = sum(budgets.values())
    images = len(split["search"])
    common_singles = min([len(domain.pool), *budgets.values()])
    physical_groups = min(domain.total, logical - (len(budgets) - 1)*common_singles)
    report = {"combination_domain": cfg.adaptive.combination_domain,
              "pool_policy": cfg.adaptive.pool_policy, "pool_size": len(domain.pool),
              "groups_by_cardinality": domain.counts, "domain_groups": domain.total,
              "logical_groups_upper_bound_by_method": budgets,
              "logical_group_image_evaluations_upper_bound": logical*images,
              "unique_physical_groups_upper_bound": physical_groups,
              "physical_faulted_inferences_upper_bound_without_retries": physical_groups*images,
              "golden_inferences_per_pass": len(split["search"]),
              "development_images": images,
              "cost_limits": "Actual unique groups depend on overlap; censoring can reduce dispatched images, interruptions/recovery add attempts and golden/warmup work. Exhaustive is an optimum only if complete. Validation and diagnostics are additional.",
              "hil_executed": False}
    atomic_write_json(output / "comparison_plan.json", report)
    return report


def main():
    import argparse
    from riftv.config import load_config
    parser = argparse.ArgumentParser(description="Audit SFI and estimate a controlled comparison, without serial access")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(plan_comparison(load_config(args.config), args.out), indent=2))


if __name__ == "__main__":
    main()
