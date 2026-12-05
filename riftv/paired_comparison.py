"""Image-paired comparisons against the search-frozen best individual fault."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np

from riftv.adaptive_search import RegisterFault, signature
from riftv.targeted_metrics import full_application, targeted_metrics, truth


def _ratio(n, d):
    return n / d if d else None


def observation(row, size, target):
    """Terminal crash/timeout is observed failure; missing telemetry is separate."""
    if row is None:
        return None, False, "missing"
    status = row.get("status", "missing")
    if (truth(row.get("inferred", False)) or not truth(row.get("dispatched", True))
            or status in ("missing", "protocol_error", "incomplete")
            or status not in ("ok", "crash", "timeout", "fatal_hang", "invoke_failed")):
        return None, False, "incomplete"
    if status not in ("crash", "timeout", "fatal_hang") and (
            not truth(row.get("result_seen", True)) or not truth(row.get("job_ack_seen", True))):
        return None, False, "incomplete"
    pred = row.get("pred_class")
    if status == "ok" and (not isinstance(pred, (int, float)) or not math.isfinite(pred) or pred < 0):
        return None, False, "incomplete"
    full = full_application(row, size)
    return bool(status == "ok" and full and pred == target), full, status


def compare_images(golden, baseline_rows, compared_rows, source, target, baseline_size, group_size,
                   phase, method, baseline_signature, group_signature, seed=1337):
    def index(rows):
        result = {}
        for row in rows:
            image = row["image_id"]
            if image in result:
                raise ValueError("Duplicate observation for an image in a committed evaluation.")
            result[image] = row
        return result
    base, group = index(baseline_rows), index(compared_rows)
    categories, images = Counter(), []
    common_rows_base, common_rows_group = [], []
    eligible = paired = 0
    for ref in golden:
        image, label = ref["image_id"], ref["label"]
        if ref["pred_class"] != label:
            continue
        b, g = base.get(image), group.get(image)
        for row in (b, g):
            if row is not None and (row.get("label") != label or row.get("golden_pred_class") != label):
                raise ValueError("Paired observation disagrees with authoritative golden identity.")
        bs, bf, bst = observation(b, baseline_size, target)
        gs, gf, gst = observation(g, group_size, target)
        if bs is not None and gs is not None:
            common_rows_base.append(b)
            common_rows_group.append(g)
        if label != source:
            continue
        eligible += 1
        if bs is None or gs is None:
            category = "unavailable_pair"
        else:
            paired += 1
            category = ("shared_successes" if bs and gs else "new_successes" if gs
                        else "lost_successes" if bs else "shared_failures")
        categories[category] += 1
        images.append({"evaluation_phase": phase, "image_id": image, "image_label": label,
                       "golden_pred_class": ref["pred_class"], "baseline_method": "best_single",
                       "compared_method": method, "baseline_group_signature": baseline_signature,
                       "compared_group_signature": group_signature,
                       "baseline_prediction": b.get("pred_class") if b else None,
                       "compared_prediction": g.get("pred_class") if g else None,
                       "baseline_full_application": bf if bs is not None else None,
                       "compared_full_application": gf if gs is not None else None,
                       "baseline_status": bst, "compared_status": gst,
                       "baseline_success": bs, "compared_success": gs, "paired_category": category})
    shared, new, lost, failed = (categories[k] for k in (
        "shared_successes", "new_successes", "lost_successes", "shared_failures"))
    basr, gasr = _ratio(shared + lost, paired), _ratio(shared + new, paired)
    bm = targeted_metrics(common_rows_base, source, target, baseline_size)
    gm = targeted_metrics(common_rows_group, source, target, group_size)
    result = {"evaluation_phase": phase, "method": method, "group_size": group_size,
              "eligible_source_images": eligible, "paired_source_images": paired,
              "unavailable_pairs": eligible - paired,
              "baseline_successes": shared + lost, "group_successes": shared + new,
              "baseline_asr": basr, "group_asr": gasr,
              "delta_asr": _ratio(new - lost, paired),
              "delta_asr_percentage_points": 100 * (new - lost) / paired if paired else None,
              "shared_successes": shared, "new_successes": new, "lost_successes": lost,
              "shared_failures": failed, "net_expansion": new - lost,
              "expansion_rate": _ratio(new, new + failed),
              "success_retention": _ratio(shared, shared + lost),
              "relative_asr": _ratio(gasr, basr) if basr is not None else None,
              "discordant_pairs": new + lost,
              "paired_control_images": gm["control_attempts"],
              "paired_dispatched_images": gm["dispatched"],
              "control_preserved": gm["preserved"], "baseline_control_preserved": bm["preserved"],
              "completed": gm["completed"], "full_application": gm["full_application"],
              "analysis_role": "exploratory; unadjusted comparisons after search selection",
              "undefined_metrics": []}
    for metric, denominator in (("preservation_integral", gm["control_attempts"]),
                                ("availability", gm["dispatched"]),
                                ("application_coverage", gm["dispatched"])):
        result[metric] = gm[metric] if denominator else None
        result["baseline_" + metric] = bm[metric] if denominator else None
        result["delta_" + metric] = gm[metric] - bm[metric] if denominator else None
    result.update(mcnemar_exact_p=None, delta_asr_ci95_paired=None,
                  statistics_status="insufficient paired source images (minimum 10)")
    if paired >= 10:
        discordant = new + lost
        # Exact two-sided binomial test of the discordant pairs, in log space.
        if not discordant:
            p = 1.
        else:
            logs = [math.lgamma(discordant + 1) - math.lgamma(k + 1)
                    - math.lgamma(discordant - k + 1) - discordant * math.log(2)
                    for k in range(min(new, lost) + 1)]
            peak = max(logs)
            p = min(1., 2 * math.exp(peak) * sum(math.exp(x - peak) for x in logs))
        # Resample image PAIRS via their empirical {-1,0,+1} difference counts.
        rng = np.random.default_rng(seed)
        samples = rng.multinomial(paired, np.array([lost, shared + failed, new]) / paired, size=10000)
        differences = (samples[:, 2] - samples[:, 0]) / paired
        result.update(mcnemar_exact_p=p, delta_asr_ci95_paired=np.quantile(differences, [.025, .975]).tolist(),
                      statistics_status="paired percentile bootstrap, 10000 resamples; descriptive, may degenerate",
                      bootstrap_seed=seed)
    for key, value in list(result.items()):
        if value is None:
            result["undefined_metrics"].append(f"{key}: zero denominator or insufficient paired data")
    return images, result


def _write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows)


def _bar_plot(path, title, rows, series, domain=(0, 1)):
    """Standalone SVG, with counts and explicit units beside every bar."""
    try:
        from matplotlib.figure import Figure
        from matplotlib.ticker import PercentFormatter, FuncFormatter
    except ImportError:
        pass  # Minimal installations retain the SVG renderer below.
    else:
        figure = Figure(figsize=(13, max(3, .6 * len(rows) * len(series))), layout="constrained")
        ax = figure.subplots()
        positions, labels = [], []
        colors = ["#2563eb", "#059669", "#dc2626", "#64748b"]
        position = 0
        for row in rows:
            for i, (key, name, count) in enumerate(series):
                value = row.get(key)
                positions.append(position)
                labels.append(f'{row["evaluation_phase"]} / {row["method"]} / {name}')
                if value is not None:
                    ax.barh(position, value, color=colors[i % 4], height=.7)
                unit = " pp" if domain[0] < 0 else "%"
                detail = f'{100*value:.2f}{unit}' if value is not None else 'undefined'
                ax.text(1.02, position, f'{detail} ({count(row)})', transform=ax.get_yaxis_transform(), va="center")
                position += 1
            position += .5
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlim(*domain)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{100*value:g} pp')
                                    if domain[0] < 0 else PercentFormatter(xmax=1))
        ax.axvline(0, color="#64748b", linewidth=.6)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Percentage points" if domain[0] < 0 else "Fraction of observed eligible image pairs")
        ax.spines[["top", "right"]].set_visible(False)
        # Keep labels as text in an editable, standalone scientific figure.
        from matplotlib import rc_context
        with rc_context({"svg.fonttype": "none"}):
            figure.savefig(path, format="svg", bbox_inches="tight")
        return
    height = 90 + len(rows) * (28 * len(series) + 28)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#111827">',
           f'<text x="20" y="25">{escape(title)}</text>']
    colors = ["#2563eb", "#059669", "#dc2626", "#64748b"]
    lo, hi = domain
    scale = lambda value: 260 + (value - lo) * 500 / (hi - lo)
    y = 60
    for row in rows:
        label = f'{row["evaluation_phase"]} / {row["method"]}'
        svg.append(f'<text x="20" y="{y}">{escape(label)}</text>')
        for i, (key, name, count) in enumerate(series):
            value = row.get(key)
            detail = count(row)
            if value is not None:
                x0, x1 = sorted((scale(0), scale(value)))
                svg.append(f'<rect x="{x0:.2f}" y="{y-12}" width="{max(.5, x1-x0):.2f}" height="16" fill="{colors[i % 4]}"/>')
                unit = " pp" if domain[0] < 0 else "%"
                text = f'{name}: {100*value:.2f}{unit} ({detail})'
            else:
                text = f'{name}: undefined ({detail})'
            svg.append(f'<text x="780" y="{y}">{escape(text)}</text>')
            y += 28
        y += 28
    svg += ['</g></svg>']
    path.write_text("".join(svg), encoding="utf-8")


def export_paired(out, frozen, phases, golden, observations, source, target, seed=1337):
    """Use only the evaluation IDs committed in frozen phase scores, never retries."""
    out = Path(out)
    images, summaries = [], []
    def group_key(score):
        return signature(RegisterFault(**f) for f in score["faults"])
    for phase, phase_info in phases.items():
        scores, ids = phase_info["methods"], set(phase_info["image_ids"])
        baseline = scores["best_single"]
        def rows_for(score):
            return [r for r in observations if r.get("evaluation_phase") == phase
                    and r.get("group_signature") == group_key(score)
                    and r.get("evaluation_id") == score["evaluation_id"]]
        for method, score in scores.items():
            rows, summary = compare_images([r for r in golden if r["image_id"] in ids],
                rows_for(baseline), rows_for(score), source, target, len(baseline["faults"]),
                len(score["faults"]), phase, method, group_key(baseline), group_key(score), seed)
            images.extend(rows)
            summary.update(evaluation_completed=score.get("evaluation_completed", True),
                           early_stopped=score.get("early_stopped", False),
                           baseline_evaluation_completed=baseline.get("evaluation_completed", True))
            summaries.append(summary)
    _write_csv(out / "paired_image_comparison.csv", images)
    _write_csv(out / "paired_comparison_summary.csv", summaries)
    payload = {"baseline": "best_single", "selection_frozen": frozen["frozen"],
               "phases": list(phases),
               "post_validation_decisions": "Exploratory; confirmation requires new independent data.",
               "analysis_role": "exploratory; no multiple-comparison adjustment",
               "missing_policy": "Only observed pairs enter ASR denominators; unavailable pairs are reported separately.",
               "confidence_interval": "95% paired empirical percentile bootstrap; 10000 resamples, minimum 10 pairs; descriptive",
               "comparisons": summaries}
    (out / "paired_comparison.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    numerator = lambda r: f'{r["group_successes"]}/{r["paired_source_images"]}'
    baseline_num = lambda r: f'{r["baseline_successes"]}/{r["paired_source_images"]}'
    _bar_plot(out / "asr_by_method.svg", "ASR: frozen best single and selected groups (observed image pairs)", summaries,
              [("baseline_asr", "single", baseline_num), ("group_asr", "group", numerator)])
    _bar_plot(out / "asr_gain_by_method.svg", "ASR gain over frozen best single (percentage points)", summaries,
              [("delta_asr", "gain", lambda r: f'{r["net_expansion"]}/{r["paired_source_images"]}')], (-1, 1))
    cat_rows = [{**r, **{k + "_rate": _ratio(r[k], r["paired_source_images"]) for k in
                        ("shared_successes", "new_successes", "lost_successes", "shared_failures")}} for r in summaries]
    _bar_plot(out / "paired_outcomes.svg", "Paired source outcomes; unavailable pairs excluded and reported in CSV", cat_rows,
              [(k + "_rate", k, lambda r, k=k: f'{r[k]}/{r["paired_source_images"]}')
               for k in ("shared_successes", "new_successes", "lost_successes", "shared_failures")])
    _bar_plot(out / "asr_by_phase.svg", "Search and independent validation (frozen groups)", summaries,
              [("group_asr", "ASR", numerator)])
    return payload
