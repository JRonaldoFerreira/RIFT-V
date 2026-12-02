"""Classify fault injection results against the golden baseline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Classification constants
# ---------------------------------------------------------------------------

NON_INJECTION_STATUSES = {
    "timer_not_fired",
    "timing_window_too_short",
    "invalid_frame",
    "invalid_register",
    "idle",
    "armed",
    "panic_non_json",
}


# ---------------------------------------------------------------------------
# Row classifier
# ---------------------------------------------------------------------------

def classify_row(row: pd.Series) -> str:
    """Classify a single fault-injection result row."""
    status = str(row.get("status", "ok"))
    if status != "ok":
        # The host scheduler emits ``fatal_hang`` (in either ``status`` or
        # ``injection_status``) when all hardware-reset strategies plus the
        # firmware-watchdog wait fail to recover the device.  Surface that
        # as a distinct ``Hang`` class so it can be reported separately
        # from ordinary crashes (which do reboot the chip).
        injection_status = str(row.get("injection_status", ""))
        if status == "fatal_hang" or injection_status == "fatal_hang":
            return "Hang"
        return "Crash"

    fault_model = str(row.get("fault_model", ""))
    if fault_model == "register":
        injection_status = str(row.get("injection_status", "injected"))
        if injection_status in NON_INJECTION_STATUSES:
            return "NoInjection"

    pred_raw = pd.to_numeric(row.get("pred_class"), errors="coerce")
    golden_pred_raw = pd.to_numeric(row.get("golden_pred_class_ref"), errors="coerce")
    label_raw = pd.to_numeric(row.get("label"), errors="coerce")
    prob_raw = pd.to_numeric(row.get("top1_prob"), errors="coerce")
    golden_prob_raw = pd.to_numeric(row.get("golden_top1_prob_ref"), errors="coerce")

    # Some fault rows may miss a golden reference (e.g., unmatched image_id).
    # Keep classification robust instead of crashing on NaN->int casts.
    if pd.isna(golden_pred_raw) or pd.isna(golden_prob_raw):
        if not pd.isna(pred_raw) and not pd.isna(label_raw) and int(pred_raw) == int(label_raw):
            return "Observed"
        return "Critical"

    if pd.isna(pred_raw) or pd.isna(label_raw) or pd.isna(prob_raw):
        return "Critical"

    pred = int(pred_raw)
    golden_pred = int(golden_pred_raw)
    label = int(label_raw)
    prob = float(prob_raw)
    golden_prob = float(golden_prob_raw)

    if pred == golden_pred and np.isclose(prob, golden_prob, atol=1e-6):
        return "Masked"
    if pred == label and golden_pred != label:
        return "Good"
    if pred == golden_pred:
        if golden_prob <= 0:
            return "Acceptable"
        drop = (golden_prob - prob) / golden_prob
        return "Acceptable" if drop < 0.05 else "Warning"
    if pred != label or prob < 0.80:
        return "Critical"
    return "Observed"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_results(results_csv: Path, output_csv: Path) -> pd.DataFrame:
    """Classify fault results in a campaign CSV.

    The CSV must contain both golden (phase=="golden") and fault rows.
    Returns the classified DataFrame (fault rows only).
    """
    df = pd.read_csv(results_csv, low_memory=False)

    golden_df = df[df["phase"] == "golden"].copy()
    fault_df = df[(df["event"] == "result") & (df["phase"] == "fault")].copy()

    if golden_df.empty:
        raise ValueError("No golden rows found in results CSV.")
    if fault_df.empty:
        raise ValueError("No fault rows found in results CSV.")

    # Build golden reference lookup from the golden phase rows.
    golden_ref = golden_df[["image_id", "pred_class", "top1_prob"]].rename(columns={
        "pred_class": "golden_pred_class_ref",
        "top1_prob": "golden_top1_prob_ref",
    })

    # Fallback: recover any image_id missing from the golden phase by
    # mining the per-fault rows.  The firmware caches golden_pred_class /
    # golden_top1_prob per image_id and echoes them on every fault result,
    # so a single non-NaN row is enough to reconstruct the reference even
    # when the golden phase dropped a sample over UART.
    if (
        "golden_pred_class" in fault_df.columns
        and "golden_top1_prob" in fault_df.columns
    ):
        existing_ids = set(golden_ref["image_id"].dropna().astype("int64").tolist())
        fb = fault_df.dropna(subset=["image_id", "golden_pred_class", "golden_top1_prob"])
        if not fb.empty:
            fb = fb[~fb["image_id"].astype("int64").isin(existing_ids)]
        if not fb.empty:
            fb = (
                fb.drop_duplicates(subset=["image_id"], keep="first")[
                    ["image_id", "golden_pred_class", "golden_top1_prob"]
                ]
                .rename(columns={
                    "golden_pred_class": "golden_pred_class_ref",
                    "golden_top1_prob": "golden_top1_prob_ref",
                })
            )
            recovered = sorted(int(x) for x in fb["image_id"].astype("int64").unique())
            print(
                f"[classify] Recovered golden reference for {len(recovered)} "
                f"image_id(s) missing from the golden phase: {recovered}"
            )
            golden_ref = pd.concat([golden_ref, fb], ignore_index=True)

    merged = fault_df.merge(golden_ref, on="image_id", how="left")

    # Enrich operator_name from op_profile rows when firmware didn't include it
    if "operator_name" in merged.columns:
        missing_mask = merged["operator_name"].isna()
        if missing_mask.any() and "operator_index" in merged.columns:
            op_profiles = df[df["event"] == "op_profile"]
            if not op_profiles.empty and "operator_index" in op_profiles.columns and "operator_name" in op_profiles.columns:
                op_map = op_profiles.dropna(subset=["operator_index", "operator_name"])
                op_map = op_map.drop_duplicates(subset=["operator_index"], keep="last")
                op_map = op_map.set_index("operator_index")["operator_name"]
                can_fill = missing_mask & merged["operator_index"].notna()
                if can_fill.any():
                    merged.loc[can_fill, "operator_name"] = (
                        merged.loc[can_fill, "operator_index"].map(op_map)
                    )

        # Fallback: fill remaining NaN operator_name/operator_index from selected faults CSV
        still_missing = merged["operator_name"].isna()
        if still_missing.any() and "fault_id" in merged.columns:
            run_dir = Path(results_csv).parent
            for sel_csv in sorted(run_dir.glob("selected_*faults.csv")):
                sel_df = pd.read_csv(sel_csv)
                name_col = "op_name" if "op_name" in sel_df.columns else "operator_name" if "operator_name" in sel_df.columns else None
                idx_col = "op_index" if "op_index" in sel_df.columns else "operator_index" if "operator_index" in sel_df.columns else None
                if name_col and "fault_id" in sel_df.columns:
                    sel_map = sel_df.dropna(subset=["fault_id"]).drop_duplicates(
                        subset=["fault_id"], keep="last"
                    ).set_index("fault_id")
                    can_fill2 = still_missing & merged["fault_id"].notna()
                    if can_fill2.any():
                        merged.loc[can_fill2, "operator_name"] = (
                            merged.loc[can_fill2, "fault_id"].map(sel_map[name_col])
                        )
                    if idx_col and "operator_index" in merged.columns:
                        idx_missing = merged["operator_index"].isna() & merged["fault_id"].notna()
                        if idx_missing.any():
                            merged.loc[idx_missing, "operator_index"] = (
                                merged.loc[idx_missing, "fault_id"].map(sel_map[idx_col])
                            )
                    break

    merged["fault_class"] = merged.apply(classify_row, axis=1)
    merged.to_csv(output_csv, index=False)
    manifest_path = Path(results_csv).parent / "run_manifest.json"
    if manifest_path.exists() and Path(output_csv).resolve().parent == manifest_path.resolve().parent:
        import json
        from riftv.adaptive_sfi import sha256
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["results_sha256"] = sha256(results_csv)
        manifest["classified_results_sha256"] = sha256(output_csv)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Print summary
    vc = merged["fault_class"].value_counts()
    total = len(merged)
    print(f"\n{'='*50}")
    print(f"Classification Summary  ({total} fault results)")
    print(f"{'='*50}")
    for cls in ["Masked", "Acceptable", "Observed", "Warning", "Critical", "Crash", "Hang", "Good", "NoInjection"]:
        n = vc.get(cls, 0)
        pct = n / total * 100 if total else 0
        print(f"  {cls:<15s}: {n:>6d}  ({pct:5.1f}%)")
    print(f"{'='*50}\n")

    return merged
