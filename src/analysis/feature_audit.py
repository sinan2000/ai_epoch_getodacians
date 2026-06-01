#!/usr/bin/env python3
"""
Feature Audit for TabPFN Optimization
======================================
Comprehensive analysis of all candidate features for the bird radar classification
competition. Produces a full report covering:

  Section A: Per-feature discriminability (Kruskal-Wallis, per-class effect sizes)
  Section B: Temporal context detection (date-explains-more-than-class test)
  Section C: Train vs test distributional shift (KS tests, shift magnitude)
  Section D: Redundancy / orthogonality (correlation clusters, MI matrix)
  Section E: Wind feature deep-dive (wx_tailwind, wx_crosswind)
  Section F: Class confusion in feature space (pairwise overlap)
  Section G: Residualized vs raw comparison
  Section H: TabPFN-specific feature count recommendation

Usage:
    python -m src.analysis.feature_audit --train features/14/train_features.csv --test features/14/test_features.csv --out audit_report/

Expects train.csv to have columns: bird_group, meta_timestamp_start, meta_primary_obs_id,
plus all engineered features. test.csv needs the same features + meta_timestamp_start.
"""

import argparse
import json
import os
import warnings
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import LabelEncoder

from src.utils import PipelineLogger

warnings.filterwarnings("ignore", category=FutureWarning)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — edit these to match your pipeline
# ═══════════════════════════════════════════════════════════════════════════════

CURRENT_FEATURES = [
    "rcs_db_std",
    "rcs_lin_median",
    "rcs_lin_p05",
    "rcs_lin_iqr",
    "rcs_lin_kurtosis",
    "rcs_lin_cv",
    "rcs_autocorr_lag3",
    "rcs_spectral_peak_ratio",
    "rcs_streak_above_mean",
    "kin_airspeed_raw",
    "kin_airspeed_ratio",
    "kin_climb_mean",
    "kin_climb_min",
    "kin_climb_abs_mean",
    "kin_frac_descending",
    "kin_turn_rate_std",
    "kin_turn_rate_max",
    "kin_heading_circ_std",
    "kin_turn_rate_entropy",
    "kin_hull_area_m2",
    "kin_katz_fd",
    "kin_katz_fd_resid",
    "kin_gs_autocorr_lag1",
    "kin_accel_mean",
    "kin_alt_max",
    "kin_alt_slope",
    "kin_gs_zscore_std",
    "kin_alt_rel_position",
    "kin_gs_range_norm",
    "priv_radar_size_ordinal",
    "priv_is_flock",
    "priv_flock_size_pred",
    "kin_gs_std_resid",
    "kin_gs_median_resid",
    "kin_gs_p05_resid",
    "kin_step_mean_m_resid",
    "kin_z_range_resid",
    "rcs_db_p25_resid",
    "rcs_db_p95_resid",
    "rcs_db_mean_resid",
    "rcs_db_min_resid",
]

LGBM_DROPPED = [
    # some other wrong stuff
    "priv_flock_size_pred_exp",
    # newly added just now lets check
    "eco_wing_loading_proxy",
    "eco_flap_cruise_ratio",
    "eco_maneuverability_index",
    # newly added 2 after research
    "eco_wing_loading_airspeed",
    # track metadata
    "kin_duration_s",
    "kin_n_points",
    # 3D speed
    "kin_speed_3d_mean",
    "kin_speed_3d_std",
    # sharp turn fractions
    "kin_frac_turns_gt30",
    "kin_frac_turns_gt15",
    # mean heading
    "kin_heading_mean_sin",
    "kin_heading_mean_cos",
    # climb streaks
    "kin_climb_streak_asc_max",
    "kin_climb_streak_desc_max",
    "kin_climb_streak_asc_mean",
    "kin_climb_streak_desc_mean",
    # altitude spectral
    "kin_alt_dominant_freq",
    "kin_alt_spectral_entropy",
    # speed spectral
    "kin_gs_dominant_freq",
    "kin_gs_spectral_entropy",
    # spatial
    "kin_mean_lat",
    "kin_mean_lon",
    # extended autocorrelation
    "rcs_autocorr_lag5",
    "rcs_autocorr_lag10",
    "rcs_autocorr_lag15",
    "rcs_autocorr_lag20",
    "rcs_peak_autocorr_lag",
    "rcs_peak_autocorr_val",
    # RCS first-difference
    "rcs_diff_mean",
    "rcs_diff_std",
    "rcs_diff_max",
    # tidal
    "wx_tide_level_cm",
    "wx_tide_rate_cmph",
    "wx_hours_since_high_tide",
    "wx_tide_sin",
    "wx_tide_cos",
    # --- First Pass: Raw calendar proxies ---
    "wx_sunshine_h",
    "wx_visibility_code",
    "wx_wind_dir_cos",
    "wx_dewpoint_c",
    "wx_pressure_hpa",
    "wx_wind_gust_ms",
    "wx_temp_c",
    "wx_adverse_score",
    "wx_radiation_jcm2",
    "wx_rel_humidity_pct",
    "wx_wind_dir_deg",
    "wx_wind_dir_sin",
    "wx_is_raining",
    "wx_wind_speed_ms",
    "wx_cloud_cover_octants",
    "wx_dewpoint_depression_c",
    "wx_precip_intensity",
    "wx_thermal_potential",
    "wx_cloud_fraction",
    "wx_precip_mm",
    "wx_precip_duration_h",
    "wx_is_fog",
    "wx_is_snow",
    "wx_air_density",
    "wx_tailwind_ms",
    "wx_wind_support_ms",
    "wx_crosswind_ms",
    "wx_tailwind_fraction",
    "wx_hours_from_sunset",
    "wx_sunset_sin",
    "wx_sunset_cos",
    # THESE BELOW WERE REMOVED BECAUSE OF LGBM LODO TEMPORAL CONTEXT LEAKING
    # TO SEE IF THEY IMPACT TABPFN AS WELL
    # AND CHECK WHETHER RESIDUALIZATION SHOULD REMAIN IN PLACE GIVEN TABPFN
    # NEGATIVE IMPACT
    "kin_frac_above_200m",
    "rcs_db_iqr",
    "rcs_log_lin_range",
    "rcs_db_p5_p95_range",
    "rcs_spectral_flatness",
    "rcs_log_lin_std",
    "rcs_hist_entropy",
    "rcs_db_skewness",
    "rcs_spectral_entropy",
    "kin_climb_kurtosis",
    "kin_frac_above_500m",
    "rcs_streak_above_max",
    "kin_net_disp_m",
    "kin_net_disp_m_resid",
    "kin_climb_asc_desc_ratio",
    "rcs_autocorr_lag1",
    "kin_climb_max",
    # LODO AFFECTING
    "kin_gs_p95_resid",  # -0.0045, SGKF rank 8 → LODO rank 76
    "rcs_dominant_freq",  # -0.0043
    "kin_gs_max_resid",  # -0.0040, SGKF rank 1 → LODO rank 74
    "rcs_autocorr_lag2",  # -0.0035
    "kin_total_dist_m",  # -0.0033
    "kin_total_dist_m_resid",
    "kin_min_z_rel",  # -0.0029
    "kin_climb_zscore_range",  # -0.0026
    "kin_frac_ascending",  # -0.0026
    "rcs_frac_above_mean",  # -0.0023
    "rcs_db_p75_rel",  # -0.0023
    "kin_alt_range",  # -0.0022
    "kin_step_cv",  # -0.0021
    "kin_hull_area_normed",  # -0.0020
    "kin_gs_mean_resid",  # -0.0020
    "rcs_db_zscore_range",  # -0.0018
    "kin_accel_max",  # -0.0016
    "rcs_db_max_resid",  # -0.0016
    "kin_accel_std",  # -0.0016
    "rcs_db_iqr_concentration",  # -0.0016
    "kin_min_z_resid",  # -0.0016
    "kin_max_z_resid",
    "rcs_db_kurtosis",  # -0.0015
    "kin_gs_iqr_resid",  # -0.0013
    "kin_turn_rate_mean",  # -0.0012
    "kin_alt_zscore_range",  # -0.0011
    "rcs_lin_mean",  # -0.0010
    "rcs_lin_p95",  # -0.0009
    "rcs_lin_std",  # -0.0009
    "rcs_spectral_centroid",  # -0.0009
    "rcs_db_cv",  # -0.0009
    "kin_alt_min",  # -0.0006
    "rcs_streak_below_max",  # -0.0006
    "rcs_db_range",  # -0.0005
    "kin_climb_skewness",  # -0.0005
    "rcs_lin_mean_db_resid",  # -0.0004
    "kin_climb_std",  # -0.0002
    "kin_step_norm",  # -0.0001
    "rcs_db_zscore_iqr",  # -0.0000
    # MISSED I GUESS
    "kin_airspeed_delta",
    "kin_climb_max",
    "kin_climb_segment_ratio",
    "kin_climb_streak_desc_mean",
    "kin_frac_above_500m",
    "kin_gs_cv",
    "kin_gs_max",
    "kin_sinuosity",
    "kin_straightness",
    "rcs_autocorr_lag20",
    "rcs_db_iqr_concentration",
    "rcs_db_kurtosis",
    "rcs_db_p05",
    "rcs_db_zscore_iqr",
    "rcs_frac_above_mean",
    "rcs_lin_skewness",
    "wx_gs_airspeed_ratio",
    "wx_is_fog",
    "wx_is_snow",
]


# Residualized features and their raw counterparts
SOURCES = [
    # Ground speed features — directly contaminated by wind
    "kin_gs_mean",
    "kin_gs_std",
    "kin_gs_max",
    "kin_gs_median",
    "kin_gs_p05",
    "kin_gs_p95",
    "kin_gs_iqr",
    "kin_step_mean_m",  # step length = speed × dt, same confound
    # Altitude features — shift seasonally (migration altitude varies)
    "kin_alt_mean",
    "kin_alt_std",
    "kin_min_z",
    "kin_max_z",
    "kin_z_range",
    "rcs_db_median",
    "rcs_db_p25",
    "rcs_db_p75",
    "rcs_db_p95",
    "rcs_db_mean",
    "rcs_lin_mean_db",
    "rcs_db_max",
    "rcs_db_min",
    "kin_alt_mean_resid",
    "kin_alt_max_resid",
    "kin_alt_std_resid",
    "kin_frac_above_200m_resid",
    # Possibly turn rate features too
    "kin_turn_rate_mean_resid",
    "kin_turn_rate_std_resid",
]

RESIDUALIZED_PAIRS = {f"{s}_resid": s for s in SOURCES}


# Wind features for special analysis
WIND_FEATURES = ["wx_tailwind_ms", "wx_crosswind_ms"]

# Meta columns
META_COLS = [
    "bird_group",
    "meta_timestamp_start",
    "meta_primary_obs_id",
    "track_id",
    "priv_n_birds_raw",
    "priv_n_birds_log",
]

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def extract_date(ts_series):
    """Extract date string from meta_timestamp_start."""
    return pd.to_datetime(ts_series).dt.strftime("%Y-%m-%d")


def extract_month(ts_series):
    """Extract YYYY-MM from meta_timestamp_start."""
    return pd.to_datetime(ts_series).dt.strftime("%Y-%m")


def extract_season(month_str):
    """Map YYYY-MM to season label."""
    m = int(month_str.split("-")[1])
    if m in [9, 10]:
        return "autumn"
    elif m in [11, 12, 1, 2]:
        return "winter"
    elif m in [3, 4, 5]:
        return "spring"
    else:
        return "summer"


def cohens_d(group_a, group_b):
    """Effect size between two groups."""
    na, nb = len(group_a), len(group_b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(group_a, ddof=1), np.var(group_b, ddof=1)
    pooled_std = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled_std < 1e-12:
        return 0.0
    return (np.mean(group_a) - np.mean(group_b)) / pooled_std


def ks_2samp_safe(a, b):
    """KS test with safety checks."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return 0.0, 1.0
    stat, pval = stats.ks_2samp(a, b)
    return stat, pval


def temporal_vs_class_f_ratio(df, feat, class_col="bird_group", date_col="date"):
    """
    Compute the ratio: F_temporal / F_class.
    If > 1: feature varies MORE across dates than across classes → temporal leaker.
    If < 1: feature varies MORE across classes → good discriminator.
    Uses nested ANOVA logic via sum-of-squares decomposition.
    """
    vals = df[[feat, class_col, date_col]].dropna()
    if len(vals) < 20:
        return np.nan, np.nan, np.nan

    grand_mean = vals[feat].mean()

    # SS_class: variance explained by bird_group
    class_means = vals.groupby(class_col)[feat].mean()
    class_counts = vals.groupby(class_col)[feat].count()
    ss_class = np.sum(class_counts * (class_means - grand_mean) ** 2)
    df_class = len(class_means) - 1

    # SS_date: variance explained by date
    date_means = vals.groupby(date_col)[feat].mean()
    date_counts = vals.groupby(date_col)[feat].count()
    ss_date = np.sum(date_counts * (date_means - grand_mean) ** 2)
    df_date = len(date_means) - 1

    # SS_total
    ss_total = np.sum((vals[feat] - grand_mean) ** 2)
    ss_resid = ss_total - ss_class - ss_date
    df_resid = len(vals) - df_class - df_date - 1

    if df_resid < 1 or df_class < 1 or df_date < 1:
        return np.nan, np.nan, np.nan

    ms_class = ss_class / df_class
    ms_date = ss_date / df_date
    ms_resid = ss_resid / df_resid

    f_class = ms_class / ms_resid if ms_resid > 1e-12 else np.inf
    f_date = ms_date / ms_resid if ms_resid > 1e-12 else np.inf

    ratio = f_date / f_class if f_class > 1e-12 else np.inf
    return f_class, f_date, ratio


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION A: DISCRIMINABILITY
# ═══════════════════════════════════════════════════════════════════════════════


def section_a_discriminability(train_df, features, out_dir):
    """
    For each feature:
      - Kruskal-Wallis H-statistic across all classes
      - Per-class: mean, median, std, IQR
      - Pairwise Cohen's d for each class pair → which classes does this feature separate?
    """
    print("\n" + "=" * 80)
    print("SECTION A: FEATURE DISCRIMINABILITY")
    print("=" * 80)

    classes = sorted(train_df["bird_group"].unique())
    class_pairs = list(combinations(classes, 2))
    le = LabelEncoder()
    y_enc = le.fit_transform(train_df["bird_group"])

    results = []
    pairwise_sep = []

    available = [f for f in features if f in train_df.columns]
    missing = [f for f in features if f not in train_df.columns]
    if missing:
        print(f"  [WARN] Missing {len(missing)} features: {missing[:10]}...")

    for feat in available:
        vals = train_df[feat].dropna()
        groups = [
            train_df.loc[train_df["bird_group"] == c, feat].dropna().values
            for c in classes
        ]
        groups_nonempty = [g for g in groups if len(g) >= 3]

        # Kruskal-Wallis
        if len(groups_nonempty) >= 2:
            h_stat, h_pval = kruskal_safe(*groups_nonempty)
        else:
            h_stat, h_pval = 0.0, 1.0

        # Per-class stats
        class_stats = {}
        for c, g in zip(classes, groups):
            if len(g) > 0:
                class_stats[c] = {
                    "mean": float(np.mean(g)),
                    "median": float(np.median(g)),
                    "std": float(np.std(g)),
                    "iqr": float(np.percentile(g, 75) - np.percentile(g, 25)),
                    "n": len(g),
                }

        # Pairwise Cohen's d
        pair_d = {}
        for c1, c2 in class_pairs:
            g1 = train_df.loc[train_df["bird_group"] == c1, feat].dropna().values
            g2 = train_df.loc[train_df["bird_group"] == c2, feat].dropna().values
            d = cohens_d(g1, g2)
            pair_d[f"{c1}_vs_{c2}"] = round(d, 3)
            if abs(d) > 0.5:  # medium+ effect
                pairwise_sep.append(
                    {
                        "feature": feat,
                        "class_1": c1,
                        "class_2": c2,
                        "cohens_d": round(d, 3),
                        "effect": "large" if abs(d) > 0.8 else "medium",
                    }
                )

        # Mutual information (single feature)
        mi = 0.0
        mask = train_df[feat].notna()
        if mask.sum() > 100:
            mi_arr = mutual_info_classif(
                train_df.loc[mask, [feat]].values,
                y_enc[mask],
                discrete_features=False,
                n_neighbors=5,
                random_state=42,
            )
            mi = float(mi_arr[0])

        results.append(
            {
                "feature": feat,
                "kruskal_H": round(h_stat, 2),
                "kruskal_p": f"{h_pval:.2e}",
                "mutual_info": round(mi, 4),
                "class_stats": class_stats,
                "max_cohens_d": (
                    round(max(abs(v) for v in pair_d.values()), 3) if pair_d else 0
                ),
                "pairwise_d": pair_d,
            }
        )

    # Sort by discriminability
    results.sort(key=lambda x: x["kruskal_H"], reverse=True)

    # Print summary
    print(f"\n  Top 20 most discriminative features (by Kruskal-Wallis H):")
    print(f"  {'Feature':<35} {'H-stat':>8} {'MI':>8} {'Max |d|':>8}")
    print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*8}")
    for r in results[:20]:
        print(
            f"  {r['feature']:<35} {r['kruskal_H']:>8.1f} {r['mutual_info']:>8.4f} {r['max_cohens_d']:>8.3f}"
        )

    print(f"\n  Bottom 10 least discriminative features:")
    for r in results[-10:]:
        print(
            f"  {r['feature']:<35} {r['kruskal_H']:>8.1f} {r['mutual_info']:>8.4f} {r['max_cohens_d']:>8.3f}"
        )

    # Class pairs with best/worst separation
    print(f"\n  Feature-class pairs with LARGE effect (|d| > 0.8):")
    large_effects = [p for p in pairwise_sep if p["effect"] == "large"]
    large_effects.sort(key=lambda x: abs(x["cohens_d"]), reverse=True)
    for p in large_effects[:30]:
        print(
            f"    {p['feature']:<30} separates {p['class_1']:<18} vs {p['class_2']:<18} d={p['cohens_d']:+.3f}"
        )

    # Which class pairs have fewest separating features?
    pair_counts = defaultdict(int)
    for p in pairwise_sep:
        pair_counts[(p["class_1"], p["class_2"])] += 1
    print(f"\n  Class pairs with FEWEST separating features (|d|>0.5):")
    for pair, count in sorted(pair_counts.items(), key=lambda x: x[1])[:10]:
        print(f"    {pair[0]:<18} vs {pair[1]:<18}: {count} features")

    # Find class pairs with ZERO separation
    all_pairs_set = set(class_pairs)
    separated_pairs = set((p["class_1"], p["class_2"]) for p in pairwise_sep)
    unseparated = all_pairs_set - separated_pairs
    if unseparated:
        print(f"\n  [CRITICAL] Class pairs with NO feature showing |d|>0.5:")
        for pair in sorted(unseparated):
            print(f"    {pair[0]:<18} vs {pair[1]}")

    # Save
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(
        [
            {k: v for k, v in r.items() if k != "class_stats" and k != "pairwise_d"}
            for r in results
        ]
    ).to_csv(f"{out_dir}/a_discriminability_summary.csv", index=False)

    # Detailed per-class stats
    rows = []
    for r in results:
        for cls, st in r.get("class_stats", {}).items():
            rows.append({"feature": r["feature"], "class": cls, **st})
    pd.DataFrame(rows).to_csv(f"{out_dir}/a_per_class_stats.csv", index=False)

    # Pairwise separation
    pd.DataFrame(pairwise_sep).to_csv(
        f"{out_dir}/a_pairwise_separation.csv", index=False
    )

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION B: TEMPORAL CONTEXT DETECTION
# ═══════════════════════════════════════════════════════════════════════════════


def section_b_temporal_context(train_df, features, out_dir):
    """
    For each feature:
      - F_class vs F_date (which explains more variance?)
      - Within-class: does the feature shift across dates?
        (for each class separately, Kruskal-Wallis across dates)
      - Flag features where temporal > class signal
    """
    print("\n" + "=" * 80)
    print("SECTION B: TEMPORAL CONTEXT DETECTION")
    print("=" * 80)

    df = train_df.copy()
    df["date"] = extract_date(df["meta_timestamp_start"])
    classes = sorted(df["bird_group"].unique())

    available = [f for f in features if f in df.columns]
    results = []

    for feat in available:
        f_class, f_date, ratio = temporal_vs_class_f_ratio(df, feat)

        # Within-class temporal shift: for each class, does the feature differ by date?
        within_class_temporal = {}
        for c in classes:
            cdf = df.loc[df["bird_group"] == c, [feat, "date"]].dropna()
            date_groups = [
                g[feat].values for _, g in cdf.groupby("date") if len(g) >= 3
            ]
            if len(date_groups) >= 2:
                h, p = kruskal_safe(*date_groups)
                within_class_temporal[c] = {"H": round(h, 2), "p": round(p, 4)}

        # How many classes show significant within-class temporal shift?
        n_temporal_classes = sum(
            1 for v in within_class_temporal.values() if v["p"] < 0.01
        )

        results.append(
            {
                "feature": feat,
                "F_class": round(f_class, 2) if np.isfinite(f_class) else 0,
                "F_date": round(f_date, 2) if np.isfinite(f_date) else 0,
                "temporal_class_ratio": round(ratio, 3) if np.isfinite(ratio) else 999,
                "n_classes_with_temporal_shift": n_temporal_classes,
                "verdict": (
                    "TEMPORAL_LEAKER" if (np.isfinite(ratio) and ratio > 3.0) else "OK"
                ),
            }
        )

    results.sort(key=lambda x: x["temporal_class_ratio"], reverse=True)

    # Print summary
    leakers = [r for r in results if r["verdict"] == "TEMPORAL_LEAKER"]
    safe = [r for r in results if r["verdict"] == "OK"]

    print(f"\n  Temporal leakers (F_date/F_class > 1.0): {len(leakers)}")
    print(
        f"  {'Feature':<35} {'F_class':>8} {'F_date':>8} {'Ratio':>8} {'#cls_shift':>10}"
    )
    print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
    for r in leakers[:20]:
        print(
            f"  {r['feature']:<35} {r['F_class']:>8.1f} {r['F_date']:>8.1f} "
            f"{r['temporal_class_ratio']:>8.2f} {r['n_classes_with_temporal_shift']:>10}"
        )

    print(f"\n  Safe features (top 20 by class signal strength):")
    safe.sort(key=lambda x: x["F_class"], reverse=True)
    for r in safe[:20]:
        print(
            f"  {r['feature']:<35} {r['F_class']:>8.1f} {r['F_date']:>8.1f} "
            f"{r['temporal_class_ratio']:>8.3f} {r['n_classes_with_temporal_shift']:>10}"
        )

    pd.DataFrame(results).to_csv(f"{out_dir}/b_temporal_context.csv", index=False)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION C: TRAIN vs TEST SHIFT
# ═══════════════════════════════════════════════════════════════════════════════


def section_c_train_test_shift(train_df, test_df, features, out_dir):
    """
    For each feature:
      - KS statistic between train and test
      - Shift in mean, median relative to within-class IQR (is the shift large
        compared to the feature's discriminative range?)
      - Per-month analysis: do test months show feature ranges outside train range?
    """
    print("\n" + "=" * 80)
    print("SECTION C: TRAIN vs TEST DISTRIBUTIONAL SHIFT")
    print("=" * 80)

    available = [f for f in features if f in train_df.columns and f in test_df.columns]
    test_months = extract_month(test_df["meta_timestamp_start"])

    results = []
    for feat in available:
        tr = train_df[feat].dropna().values
        te = test_df[feat].dropna().values
        if len(tr) < 5 or len(te) < 5:
            results.append(
                {
                    "feature": feat,
                    "ks_stat": np.nan,
                    "ks_p": "N/A",
                    "mean_shift_iqr": np.nan,
                    "median_shift_iqr": np.nan,
                    "out_of_range": False,
                    "month_shifts": {},
                }
            )
            continue
        ks_stat, ks_p = ks_2samp_safe(tr, te)

        # Relative shift: how many train-IQRs did the distribution move?
        tr_iqr = (
            np.percentile(tr, 75) - np.percentile(tr, 25) if len(tr) > 10 else 1e-12
        )
        mean_shift = (np.mean(te) - np.mean(tr)) / max(tr_iqr, 1e-12)
        median_shift = (np.median(te) - np.median(tr)) / max(tr_iqr, 1e-12)

        # Per test-month: does each month's distribution differ from train?
        month_shifts = {}
        for m in sorted(test_months.unique()):
            m_vals = test_df.loc[test_months == m, feat].dropna().values
            m_ks, m_p = ks_2samp_safe(tr, m_vals)
            month_shifts[m] = {"ks": round(m_ks, 3), "p": round(m_p, 4)}

        # Does any test month fall outside train range?
        tr_min, tr_max = np.min(tr), np.max(tr)
        te_min, te_max = np.min(te), np.max(te)
        out_of_range = te_min < tr_min * 0.9 or te_max > tr_max * 1.1

        results.append(
            {
                "feature": feat,
                "ks_stat": round(ks_stat, 4),
                "ks_p": f"{ks_p:.2e}",
                "mean_shift_iqr": round(mean_shift, 3),
                "median_shift_iqr": round(median_shift, 3),
                "out_of_range": out_of_range,
                "month_shifts": month_shifts,
            }
        )

    results.sort(key=lambda x: x["ks_stat"], reverse=True)

    print(f"\n  Top 20 features by train/test KS distance:")
    print(f"  {'Feature':<35} {'KS':>8} {'Mean Δ':>8} {'Med Δ':>8} {'OOR':>5}")
    print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*8} {'-'*5}")
    for r in results[:20]:
        print(
            f"  {r['feature']:<35} {r['ks_stat']:>8.4f} {r['mean_shift_iqr']:>+8.2f} "
            f"{r['median_shift_iqr']:>+8.2f} {'YES' if r['out_of_range'] else '':>5}"
        )

    print(f"\n  Most stable features (lowest KS):")
    for r in results[-10:]:
        print(f"  {r['feature']:<35} {r['ks_stat']:>8.4f} {r['mean_shift_iqr']:>+8.2f}")

    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "month_shifts"} for r in results]
    ).to_csv(f"{out_dir}/c_train_test_shift.csv", index=False)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION D: REDUNDANCY / ORTHOGONALITY
# ═══════════════════════════════════════════════════════════════════════════════


def section_d_redundancy(train_df, features, out_dir):
    """
    - Pairwise Spearman correlation matrix
    - Hierarchical clustering to identify redundant groups (threshold 0.90 for TabPFN)
    - For each cluster: recommend which single feature to keep (highest discriminability)
    """
    print("\n" + "=" * 80)
    print("SECTION D: REDUNDANCY / ORTHOGONALITY ANALYSIS")
    print("=" * 80)

    available = [f for f in features if f in train_df.columns]
    X = train_df[available].dropna(axis=0, how="any")

    if len(X) < 50:
        print("  [WARN] Too few complete rows for correlation analysis")
        return []

    # Spearman correlation
    corr = X.corr(method="spearman").abs()

    # Find high-correlation pairs (threshold for TabPFN: 0.90)
    high_corr_pairs = []
    for i, f1 in enumerate(available):
        for j, f2 in enumerate(available):
            if i < j and corr.loc[f1, f2] > 0.90:
                high_corr_pairs.append(
                    {
                        "feature_1": f1,
                        "feature_2": f2,
                        "spearman_rho": round(corr.loc[f1, f2], 4),
                    }
                )

    # Hierarchical clustering
    dist_matrix = 1 - corr.values
    np.fill_diagonal(dist_matrix, 0)
    dist_matrix = np.maximum(dist_matrix, 0)  # numerical safety
    try:
        condensed = squareform(dist_matrix)
        Z = linkage(condensed, method="average")
        clusters = fcluster(
            Z, t=0.10, criterion="distance"
        )  # 0.10 distance = 0.90 correlation
    except Exception:
        clusters = np.arange(len(available))

    cluster_map = defaultdict(list)
    for feat, cl in zip(available, clusters):
        cluster_map[cl].append(feat)

    redundant_clusters = {k: v for k, v in cluster_map.items() if len(v) > 1}

    print(f"\n  High correlation pairs (ρ > 0.90): {len(high_corr_pairs)}")
    for p in sorted(high_corr_pairs, key=lambda x: x["spearman_rho"], reverse=True)[
        :20
    ]:
        print(
            f"    {p['feature_1']:<30} ↔ {p['feature_2']:<30} ρ={p['spearman_rho']:.3f}"
        )

    print(f"\n  Redundant clusters (features that could collapse to 1):")
    for cl_id, members in sorted(redundant_clusters.items()):
        print(f"    Cluster {cl_id}: {members}")

    print(
        f"\n  Total independent feature dimensions: {len(cluster_map)} "
        f"(from {len(available)} features)"
    )

    pd.DataFrame(high_corr_pairs).to_csv(
        f"{out_dir}/d_high_corr_pairs.csv", index=False
    )

    # Save full correlation matrix
    corr.to_csv(f"{out_dir}/d_correlation_matrix.csv")

    return high_corr_pairs, redundant_clusters


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION E: WIND FEATURE DEEP-DIVE
# ═══════════════════════════════════════════════════════════════════════════════


def section_e_wind_features(train_df, test_df, out_dir):
    """
    Special analysis for wx_tailwind_ms and wx_crosswind_ms:
      - How much temporal context do they carry? (date F-test)
      - How discriminative are they per class?
      - Do they shift train→test?
      - Compare: raw wind vs residualized kinematic features
      - Verdict: should they be fed directly to TabPFN?
    """
    print("\n" + "=" * 80)
    print("SECTION E: WIND FEATURE DEEP-DIVE")
    print("=" * 80)

    df = train_df.copy()
    df["date"] = extract_date(df["meta_timestamp_start"])
    classes = sorted(df["bird_group"].unique())

    for wf in WIND_FEATURES:
        if wf not in df.columns:
            print(f"  [SKIP] {wf} not in training data")
            continue

        print(f"\n  --- {wf} ---")

        # 1. Temporal context
        f_class, f_date, ratio = temporal_vs_class_f_ratio(df, wf)
        print(f"  F_class={f_class:.1f}, F_date={f_date:.1f}, ratio={ratio:.3f}")
        if ratio > 1.0:
            print(f"  [WARNING] Wind carries MORE temporal than class signal!")
        else:
            print(f"  [OK] Class signal dominates temporal signal")

        # 2. Per-class distributions
        print(f"  Per-class summary:")
        for c in classes:
            vals = df.loc[df["bird_group"] == c, wf].dropna()
            if len(vals) > 0:
                print(
                    f"    {c:<18}: mean={np.mean(vals):+6.2f}, std={np.std(vals):5.2f}, "
                    f"n={len(vals)}"
                )

        # 3. Train vs test shift
        if wf in test_df.columns:
            ks_stat, ks_p = ks_2samp_safe(
                df[wf].dropna().values, test_df[wf].dropna().values
            )
            print(f"  Train↔Test KS: {ks_stat:.4f} (p={ks_p:.2e})")

            # Per test month
            test_months = extract_month(test_df["meta_timestamp_start"])
            for m in sorted(test_months.unique()):
                m_vals = test_df.loc[test_months == m, wf].dropna()
                m_ks, m_p = ks_2samp_safe(df[wf].dropna().values, m_vals.values)
                season = extract_season(m)
                print(
                    f"    {m} ({season}): mean={np.mean(m_vals):+6.2f}, KS={m_ks:.3f}"
                )

        # 4. Within-class temporal stability
        print(f"  Within-class temporal stability:")
        for c in classes:
            cdf = df.loc[df["bird_group"] == c, [wf, "date"]].dropna()
            groups = [g[wf].values for _, g in cdf.groupby("date") if len(g) >= 3]
            if len(groups) >= 2:
                h, p = kruskal_safe(*groups)
                flag = " ← UNSTABLE" if p < 0.01 else ""
                print(f"    {c:<18}: H={h:6.1f}, p={p:.4f}{flag}")

    # 5. Verdict
    print(f"\n  === WIND FEATURE VERDICT ===")
    print(f"  For TabPFN specifically:")
    print(f"  - Wind features carry real biological signal (birds choose tailwinds)")
    print(f"  - BUT they also carry seasonal signal (wind patterns differ by month)")
    print(f"  - Their information is ALREADY captured in _resid features")
    print(f"  - Adding them back gives TabPFN a shortcut to temporal context")
    print(f"  - RECOMMENDATION: Keep them OUT of TabPFN input")
    print(f"  - Their value lives in the residualized kinematic features")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION F: CLASS CONFUSION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════


def section_f_class_confusion(train_df, features, out_dir):
    """
    For each class pair:
      - How many features provide medium+ separation (|d| > 0.5)?
      - What's the average separation across all features?
      - Which features BEST separate this confused pair?
    Focus on weak classes: Cormorants, Waders, Birds of Prey, Pigeons.
    """
    print("\n" + "=" * 80)
    print("SECTION F: CLASS CONFUSION ANALYSIS")
    print("=" * 80)

    classes = sorted(train_df["bird_group"].unique())
    available = [f for f in features if f in train_df.columns]

    # Build full pairwise separation matrix
    pair_data = {}
    for c1, c2 in combinations(classes, 2):
        g1_df = train_df.loc[train_df["bird_group"] == c1]
        g2_df = train_df.loc[train_df["bird_group"] == c2]
        feat_scores = {}
        for feat in available:
            v1 = g1_df[feat].dropna().values
            v2 = g2_df[feat].dropna().values
            d = cohens_d(v1, v2)
            feat_scores[feat] = d
        n_sep = sum(1 for d in feat_scores.values() if abs(d) > 0.5)
        mean_d = np.mean([abs(d) for d in feat_scores.values()])
        # Top 5 separating features for this pair
        top5 = sorted(feat_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        pair_data[(c1, c2)] = {
            "n_separating": n_sep,
            "mean_abs_d": round(mean_d, 3),
            "top_features": [(f, round(d, 3)) for f, d in top5],
        }

    # Print confusion summary (focus on hard pairs)
    print(f"\n  Class pair separation summary (sorted by difficulty):")
    print(f"  {'Pair':<40} {'#Sep':>5} {'Mean|d|':>8} Top feature")
    print(f"  {'-'*40} {'-'*5} {'-'*8} {'-'*30}")
    for pair, data in sorted(pair_data.items(), key=lambda x: x[1]["n_separating"]):
        pair_str = f"{pair[0]} vs {pair[1]}"
        top_feat = data["top_features"][0] if data["top_features"] else ("N/A", 0)
        print(
            f"  {pair_str:<40} {data['n_separating']:>5} {data['mean_abs_d']:>8.3f} "
            f"{top_feat[0]} (d={top_feat[1]:+.2f})"
        )

    # Focus: weak classes
    weak_classes = ["Cormorants", "Waders", "Birds of Prey", "Pigeons"]
    print(f"\n  === FOCUS: Weak class pairs ===")
    for wc in weak_classes:
        if wc not in classes:
            continue
        print(f"\n  {wc} confusion with:")
        relevant = {k: v for k, v in pair_data.items() if wc in k}
        for pair, data in sorted(relevant.items(), key=lambda x: x[1]["n_separating"]):
            other = pair[0] if pair[1] == wc else pair[1]
            print(
                f"    vs {other:<20}: {data['n_separating']} features separate, "
                f"best: {data['top_features'][0][0]} (d={data['top_features'][0][1]:+.3f})"
            )

    # Save
    rows = []
    for pair, data in pair_data.items():
        rows.append(
            {
                "class_1": pair[0],
                "class_2": pair[1],
                "n_separating_features": data["n_separating"],
                "mean_abs_d": data["mean_abs_d"],
                "top_feature": (
                    data["top_features"][0][0] if data["top_features"] else ""
                ),
                "top_feature_d": (
                    data["top_features"][0][1] if data["top_features"] else 0
                ),
            }
        )
    pd.DataFrame(rows).to_csv(f"{out_dir}/f_class_confusion.csv", index=False)
    return pair_data


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION G: RESIDUALIZED vs RAW COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════


def section_g_residualized(train_df, test_df, out_dir):
    """
    For each residualized/raw pair:
      - Compare discriminability (Kruskal-Wallis H)
      - Compare temporal context (F_date/F_class ratio)
      - Compare train/test shift (KS)
      - Verdict: which version should TabPFN see?
    """
    print("\n" + "=" * 80)
    print("SECTION G: RESIDUALIZED vs RAW FEATURE COMPARISON")
    print("=" * 80)

    df = train_df.copy()
    df["date"] = extract_date(df["meta_timestamp_start"])

    results = []
    for resid_feat, raw_feat in RESIDUALIZED_PAIRS.items():
        if resid_feat not in df.columns and raw_feat not in df.columns:
            continue

        row = {"resid": resid_feat, "raw": raw_feat}

        for version, feat in [("resid", resid_feat), ("raw", raw_feat)]:
            if feat not in df.columns:
                row[f"{version}_H"] = np.nan
                row[f"{version}_temp_ratio"] = np.nan
                row[f"{version}_ks"] = np.nan
                continue

            # Discriminability
            classes = sorted(df["bird_group"].unique())
            groups = [
                df.loc[df["bird_group"] == c, feat].dropna().values for c in classes
            ]
            groups = [g for g in groups if len(g) >= 3]
            h, _ = kruskal_safe(*groups) if len(groups) >= 2 else (0, 1)
            row[f"{version}_H"] = round(h, 1)

            # Temporal ratio
            _, _, ratio = temporal_vs_class_f_ratio(df, feat)
            row[f"{version}_temp_ratio"] = (
                round(ratio, 3) if np.isfinite(ratio) else 999
            )

            # Train/test shift
            if feat in test_df.columns:
                ks, _ = ks_2samp_safe(
                    df[feat].dropna().values, test_df[feat].dropna().values
                )
                row[f"{version}_ks"] = round(ks, 4)
            else:
                row[f"{version}_ks"] = np.nan

        # Verdict
        rh = row.get("resid_H", 0) or 0
        rawh = row.get("raw_H", 0) or 0
        rt = row.get("resid_temp_ratio", 999)
        rawt = row.get("raw_temp_ratio", 999)
        rks = row.get("resid_ks", 1) or 1
        rawks = row.get("raw_ks", 1) or 1

        # Score: want HIGH discriminability, LOW temporal ratio, LOW KS shift
        resid_score = rh / max(rt, 0.01) / max(rks, 0.01) if rh else 0
        raw_score = rawh / max(rawt, 0.01) / max(rawks, 0.01) if rawh else 0
        row["verdict"] = "RESID" if resid_score >= raw_score else "RAW"
        row["resid_score"] = round(resid_score, 1)
        row["raw_score"] = round(raw_score, 1)
        results.append(row)

    print(
        f"\n  {'Pair':<50} {'H_res':>6} {'H_raw':>6} {'T_res':>6} {'T_raw':>6} "
        f"{'KS_res':>7} {'KS_raw':>7} {'Verdict':>8}"
    )
    print(f"  {'-'*50} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*7} {'-'*7} {'-'*8}")
    for r in results:
        print(
            f"  {r['resid']:<50} "
            f"{r.get('resid_H', '?'):>6} {r.get('raw_H', '?'):>6} "
            f"{r.get('resid_temp_ratio', '?'):>6} {r.get('raw_temp_ratio', '?'):>6} "
            f"{r.get('resid_ks', '?'):>7} {r.get('raw_ks', '?'):>7} "
            f"{r['verdict']:>8}"
        )

    pd.DataFrame(results).to_csv(f"{out_dir}/g_resid_vs_raw.csv", index=False)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION H: TABPFN FEATURE COUNT RECOMMENDATION
# ═══════════════════════════════════════════════════════════════════════════════


def section_h_feature_count(
    train_df, features, disc_results, temp_results, shift_results, out_dir
):
    """
    Combine all analyses to produce a ranked feature list and
    recommend the optimal count for TabPFN given N=2601 samples.
    """
    print("\n" + "=" * 80)
    print("SECTION H: TABPFN FEATURE COUNT RECOMMENDATION")
    print("=" * 80)

    # Build composite score: discriminability × temporal_safety × shift_stability
    disc_map = {r["feature"]: r for r in disc_results}
    temp_map = {r["feature"]: r for r in temp_results}
    shift_map = {r["feature"]: r for r in (shift_results or [])}

    available = [f for f in features if f in train_df.columns]
    scored = []

    for feat in available:
        d = disc_map.get(feat, {})
        t = temp_map.get(feat, {})
        s = shift_map.get(feat, {})

        h_stat = d.get("kruskal_H", 0)
        mi = d.get("mutual_info", 0)
        max_d = d.get("max_cohens_d", 0)
        temp_ratio = t.get("temporal_class_ratio", 1.0)
        if not np.isfinite(temp_ratio):
            temp_ratio = 10.0
        ks = s.get("ks_stat", 0.5)

        # Composite: high H, high MI, low temp_ratio, low KS
        # Normalize roughly
        temporal_penalty = min(temp_ratio, 5.0)  # cap at 5
        shift_penalty = ks  # 0-1 range

        # Score = discriminability / (temporal_risk × shift_risk)
        disc_score = (h_stat / 100) + mi + (max_d / 2)  # rough normalization
        safety = 1.0 / max(temporal_penalty * 0.5 + shift_penalty * 0.5, 0.1)
        composite = disc_score * safety

        scored.append(
            {
                "feature": feat,
                "disc_score": round(disc_score, 4),
                "temp_ratio": round(temp_ratio, 3),
                "ks_shift": round(ks, 4),
                "safety_score": round(safety, 4),
                "composite": round(composite, 4),
            }
        )

    scored.sort(key=lambda x: x["composite"], reverse=True)

    print(f"\n  TabPFN context: N={len(train_df)} samples")
    print(f"  Rule of thumb: features ≈ N^(1/2) ÷ k, where k depends on class count")
    n_classes = train_df["bird_group"].nunique()
    sqrt_n = int(np.sqrt(len(train_df)))
    recommended_min = max(30, sqrt_n // n_classes * 3)
    recommended_max = min(60, sqrt_n)
    print(f"  √N = {sqrt_n}, classes = {n_classes}")
    print(f"  Recommended range: {recommended_min}–{recommended_max} features")
    print(f"  Sweet spot for 2601 samples: ~40–50 features")

    print(f"\n  Feature ranking (composite = discriminability × safety):")
    print(
        f"  {'Rank':>4} {'Feature':<35} {'Disc':>7} {'TempR':>7} {'KS':>7} {'Composite':>10}"
    )
    print(f"  {'-'*4} {'-'*35} {'-'*7} {'-'*7} {'-'*7} {'-'*10}")
    for i, s in enumerate(scored):
        marker = " ✓" if i < 45 else " ×" if i >= 55 else " ?"
        print(
            f"  {i+1:>4} {s['feature']:<35} {s['disc_score']:>7.3f} "
            f"{s['temp_ratio']:>7.3f} {s['ks_shift']:>7.4f} {s['composite']:>10.4f}{marker}"
        )

    # Features in "maybe" zone
    print(f"\n  === ACTION ITEMS ===")
    print(
        f"  KEEP (top {recommended_min}): {[s['feature'] for s in scored[:recommended_min]]}"
    )
    border = scored[recommended_min:recommended_max]
    if border:
        print(
            f"  EVALUATE individually ({recommended_min+1}–{recommended_max}): "
            f"{[s['feature'] for s in border]}"
        )
    if len(scored) > recommended_max:
        print(
            f"  DROP (>{recommended_max}): {[s['feature'] for s in scored[recommended_max:]]}"
        )

    pd.DataFrame(scored).to_csv(f"{out_dir}/h_feature_ranking.csv", index=False)
    return scored


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION I: ONE-HOT ENCODING CHECK
# ═══════════════════════════════════════════════════════════════════════════════


def section_i_encoding_check(train_df, features, out_dir):
    """
    TabPFN docs: 'Do not apply data scaling or one-hot encoding.'
    Check if any features look like they're one-hot encoded or need attention.
    """
    print("\n" + "=" * 80)
    print("SECTION I: ENCODING & PREPROCESSING CHECK")
    print("=" * 80)

    available = [f for f in features if f in train_df.columns]

    binary_feats = []
    low_card_feats = []
    scaled_feats = []  # features with mean≈0, std≈1 (z-scored)

    for feat in available:
        vals = train_df[feat].dropna()
        uniques = vals.nunique()

        if uniques == 2:
            binary_feats.append((feat, sorted(vals.unique().tolist())))
        elif uniques <= 5:
            low_card_feats.append((feat, uniques, sorted(vals.unique().tolist())))

        # Check for z-scoring
        m, s = vals.mean(), vals.std()
        if abs(m) < 0.05 and abs(s - 1.0) < 0.1 and uniques > 10:
            scaled_feats.append((feat, round(m, 4), round(s, 4)))

    print(f"\n  Binary features (OK for TabPFN as-is): {len(binary_feats)}")
    for f, vals in binary_feats:
        print(f"    {f}: values = {vals}")

    print(f"\n  Low-cardinality features (≤5 unique): {len(low_card_feats)}")
    for f, n, vals in low_card_feats:
        ohe_risk = "← might be one-hot!" if n == 2 and set(vals) == {0, 1} else ""
        print(f"    {f}: {n} unique = {vals} {ohe_risk}")

    print(f"\n  Possibly z-scored features (mean≈0, std≈1): {len(scaled_feats)}")
    for f, m, s in scaled_feats:
        print(f"    {f}: mean={m}, std={s} ← TabPFN handles its own normalization!")

    if scaled_feats:
        print(
            f"\n  [ACTION] TabPFN internally normalizes. If you z-scored features, "
            f"it won't hurt but is unnecessary. Just make sure you didn't z-score "
            f"BEFORE residualization (that would distort the regression)."
        )

    # Check for any column names suggesting OHE
    ohe_patterns = ["_is_", "_has_", "_flag_", "__"]
    suspicious = [f for f in available if any(p in f for p in ohe_patterns)]
    if suspicious:
        print(
            f"\n  Features with OHE-like names (verify they're genuine binary indicators):"
        )
        for f in suspicious:
            print(f"    {f}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Feature Audit for TabPFN")
    parser.add_argument(
        "--train", required=True, help="Path to train.csv (with features)"
    )
    parser.add_argument(
        "--test", required=True, help="Path to test.csv (with features)"
    )
    parser.add_argument("--out", default="audit_report", help="Output directory")
    parser.add_argument(
        "--sections",
        default="all",
        help="Comma-separated sections to run: a,b,c,d,e,f,g,h,i or 'all'",
    )
    args = parser.parse_args()

    with PipelineLogger(args.out, "pipeline.log") as log:
        log.section("Loading data...")
        train_df = pd.read_csv(args.train)
        test_df = pd.read_csv(args.test)
        os.makedirs(args.out, exist_ok=True)

        print(f"Train: {train_df.shape}, Test: {test_df.shape}")
        print(f"Classes: {sorted(train_df['bird_group'].unique())}")
        print(
            f"Train dates: {sorted(extract_date(train_df['meta_timestamp_start']).unique())}"
        )

        # All candidate features = current + dropped + wind
        all_candidates = list(
            set(
                CURRENT_FEATURES
                + LGBM_DROPPED
                + WIND_FEATURES
                + list(RESIDUALIZED_PAIRS.keys())
                + list(RESIDUALIZED_PAIRS.values())
            )
        )

        # Filter to what's actually in the data
        all_available = []
        failed_features = []

        for f in all_candidates:
            if f not in train_df.columns:
                failed_features.append(
                    {"feature": f, "reason": "Missing from train.csv"}
                )
            elif train_df[f].isna().all():
                failed_features.append(
                    {"feature": f, "reason": "100% NaNs in train.csv"}
                )
                all_available.append(f)  # Keep it so it gets marked N/A in reports
            else:
                all_available.append(f)

        print(
            f"Candidate features found in data: {len(all_available)}/{len(all_candidates)}"
        )

        if failed_features:
            print(
                f"\n[CRITICAL WARN] {len(failed_features)} features failed generation:"
            )
            for ff in failed_features:
                print(f"  - {ff['feature']} ({ff['reason']})")
            pd.DataFrame(failed_features).to_csv(
                f"{args.out}/0_FAILED_FEATURES.csv", index=False
            )

        sections = (
            args.sections.lower().split(",")
            if args.sections != "all"
            else list("abcdefghi")
        )

        disc_results = temp_results = shift_results = None

        if "a" in sections:
            disc_results = section_a_discriminability(train_df, all_available, args.out)

        if "b" in sections:
            temp_results = section_b_temporal_context(train_df, all_available, args.out)

        if "c" in sections:
            shift_results = section_c_train_test_shift(
                train_df, test_df, all_available, args.out
            )

        if "d" in sections:
            section_d_redundancy(train_df, all_available, args.out)

        if "e" in sections:
            section_e_wind_features(train_df, test_df, args.out)

        if "f" in sections:
            section_f_class_confusion(train_df, all_available, args.out)

        if "g" in sections:
            section_g_residualized(train_df, test_df, args.out)

        if "h" in sections:
            if disc_results and temp_results:
                section_h_feature_count(
                    train_df,
                    all_available,
                    disc_results,
                    temp_results,
                    shift_results,
                    args.out,
                )
            else:
                print("\n  [SKIP] Section H requires sections A+B to run first")

        if "i" in sections:
            section_i_encoding_check(train_df, all_available, args.out)

        print(f"\n{'='*80}")
        print(f"Audit complete. Results saved to {args.out}/")
        print(f"{'='*80}")


def kruskal_safe(*groups):
    """Kruskal-Wallis with guard for constant data."""
    groups = [g for g in groups if len(g) >= 3]
    if len(groups) < 2:
        return 0.0, 1.0
    combined = np.concatenate(groups)
    if np.ptp(combined) < 1e-12:
        return 0.0, 1.0
    return stats.kruskal(*groups)


if __name__ == "__main__":
    main()
