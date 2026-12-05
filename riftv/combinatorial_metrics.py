"""Descriptive gains against measured components and the frozen global single."""
from riftv.adaptive_search import RegisterFault, signature


def interaction_metrics(scores):
    scores = {name: {**s, "group_size": s.get("group_size", len(s["faults"]))} for name, s in scores.items()}
    singles = {signature(RegisterFault(**f) for f in s["faults"]): s for s in scores.values()
               if s["group_size"] == 1 and s.get("evaluation_completed", True)}
    global_single = scores.get("best_single")
    rows = []
    for method, score in scores.items():
        faults = [RegisterFault(**f) for f in score["faults"]]
        parts = [singles.get(signature([f])) for f in faults]
        complete = score.get("evaluation_completed", True) and all(p is not None for p in parts)
        own = max(p["asr_integral"] for p in parts) if complete else None
        global_asr = (global_single["asr_integral"] if global_single is not None
                      and global_single.get("evaluation_completed", True) else None)
        rows.append({"method": method, "signature": signature(faults), "group_size": score["group_size"],
                     "asr": score["asr_integral"], "successes": score["target_successes"],
                     "denominator": score["source_attempts"], "best_component_asr": own,
                     "gain_over_own_components": score["asr_integral"] - own if own is not None else None,
                     "frozen_best_single_asr": global_asr,
                     "gain_over_global_search_single": score["asr_integral"] - global_asr if complete and global_asr is not None else None,
                     "preservation": score["preservation_integral"], "availability": score["availability"],
                     "full_application_coverage": score["application_coverage"],
                     "complete_components": complete,
                     "interpretation": "descriptive difference; does not demonstrate causal interaction or statistical synergy"})
    return rows
