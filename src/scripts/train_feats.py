"""
feature_class_analysis.py — Per-feature discriminative power across bird groups.

Prints one row per feature with:
  - Kruskal-Wallis H statistic (higher = more discriminative across classes)
  - Per-class median values
  - Overall coefficient of variation across class medians (spread signal)

Usage:
    python -m src.scripts.feature_class_analysis
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from scipy.stats import kruskal

from src.utils import TRAIN_DROP_COLS, TARGET_COL, latest_version_file


def _feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = TRAIN_DROP_COLS | {TARGET_COL}
    return [c for c in df.columns if c not in exclude]


def main():
    train_path = latest_version_file("features", "train_features.csv")
    print(f"[analysis] Loading {train_path}")
    df = pd.read_csv(train_path)

    feat_cols = _feature_cols(df)
    feat_cols = [c for c in feat_cols if c in df.columns]
    print(f"[analysis] {len(feat_cols)} features, {len(df)} rows")

    classes = sorted(df[TARGET_COL].unique())
    class_short = {
        "Birds of Prey": "Rapt",
        "Clutter": "Clut",
        "Cormorants": "Corm",
        "Ducks": "Duck",
        "Geese": "Gees",
        "Gulls": "Gull",
        "Pigeons": "Pige",
        "Songbirds": "Song",
        "Waders": "Wade",
    }
    short_names = [class_short.get(c, c[:4]) for c in classes]

    # Group data once
    grouped = {c: df.loc[df[TARGET_COL] == c] for c in classes}

    results = []
    for feat in feat_cols:
        col = df[feat].dropna()
        if col.nunique() < 2:
            continue

        # Per-class medians
        medians = {}
        class_arrays = []
        for c in classes:
            vals = grouped[c][feat].dropna()
            medians[c] = vals.median() if len(vals) > 0 else np.nan
            if len(vals) > 0:
                class_arrays.append(vals.values)

        # Kruskal-Wallis H test (non-parametric ANOVA)
        try:
            h_stat, p_val = kruskal(*class_arrays) if len(class_arrays) >= 2 else (0, 1)
        except ValueError:
            h_stat, p_val = 0, 1

        # Spread: std of medians / mean of medians (coefficient of variation)
        med_vals = np.array([medians[c] for c in classes if not np.isnan(medians[c])])
        if len(med_vals) > 0 and np.abs(med_vals.mean()) > 1e-9:
            cv = np.std(med_vals) / np.abs(np.mean(med_vals))
        else:
            cv = np.std(med_vals) if len(med_vals) > 0 else 0

        results.append({
            "feature": feat,
            "H_stat": h_stat,
            "p_val": p_val,
            "cv_medians": cv,
            **{c: medians[c] for c in classes},
        })

    res_df = pd.DataFrame(results).sort_values("H_stat", ascending=False)

    # ── Print compact table ───────────────────────────────────────
    # Header
    hdr_feat = f"{'Feature':<35s}"
    hdr_h = f"{'H-stat':>8s}"
    hdr_cv = f"{'CV':>6s}"
    hdr_cls = "  ".join(f"{s:>7s}" for s in short_names)
    header = f"{hdr_feat} {hdr_h} {hdr_cv}  {hdr_cls}"
    sep = "─" * len(header)

    print(f"\n{sep}")
    print("  FEATURE DISCRIMINATIVE POWER (sorted by Kruskal-Wallis H)")
    print(f"  Higher H = more separation between classes.  CV = spread of class medians.")
    print(f"{sep}")
    print(header)
    print(sep)

    for _, row in res_df.iterrows():
        feat_str = f"{row['feature']:<35s}"
        h_str = f"{row['H_stat']:8.1f}"
        cv_str = f"{row['cv_medians']:6.2f}"

        med_strs = []
        med_vals = [row[c] for c in classes]
        # Highlight min/max per row
        valid = [(i, v) for i, v in enumerate(med_vals) if not np.isnan(v)]
        if valid:
            min_i = min(valid, key=lambda x: x[1])[0]
            max_i = max(valid, key=lambda x: x[1])[0]
        else:
            min_i = max_i = -1

        for i, c in enumerate(classes):
            v = row[c]
            if np.isnan(v):
                med_strs.append(f"{'--':>7s}")
            elif abs(v) >= 1000:
                med_strs.append(f"{v:7.0f}")
            elif abs(v) >= 10:
                med_strs.append(f"{v:7.1f}")
            elif abs(v) >= 0.1:
                med_strs.append(f"{v:7.2f}")
            else:
                med_strs.append(f"{v:7.3f}")

        cls_str = "  ".join(med_strs)
        sig = "***" if row["p_val"] < 0.001 else "** " if row["p_val"] < 0.01 else "*  " if row["p_val"] < 0.05 else "   "
        print(f"{feat_str} {h_str} {cv_str}  {cls_str} {sig}")

    print(sep)
    print(f"  Total features: {len(res_df)}")
    print(f"  *** p<0.001  ** p<0.01  * p<0.05")

    n_sig = (res_df["p_val"] < 0.001).sum()
    print(f"  Features with p<0.001: {n_sig}/{len(res_df)}")

    # ── Top 10 most discriminative ────────────────────────────────
    print(f"\n{'─'*60}")
    print("  TOP 15 MOST DISCRIMINATIVE FEATURES")
    print(f"{'─'*60}")
    for i, (_, row) in enumerate(res_df.head(15).iterrows()):
        print(f"  {i+1:2d}. {row['feature']:<35s}  H={row['H_stat']:8.1f}  CV={row['cv_medians']:.2f}")

    # ── Bottom 10 least discriminative ────────────────────────────
    print(f"\n{'─'*60}")
    print("  BOTTOM 10 LEAST DISCRIMINATIVE FEATURES")
    print(f"{'─'*60}")
    for i, (_, row) in enumerate(res_df.tail(10).iterrows()):
        print(f"  {i+1:2d}. {row['feature']:<35s}  H={row['H_stat']:8.1f}  p={row['p_val']:.3f}")


if __name__ == "__main__":
    main()