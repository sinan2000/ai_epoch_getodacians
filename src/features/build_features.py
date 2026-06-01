"""
build_features.py — Main feature engineering pipeline.

Usage:
    python -m src.features.build_features

Pipeline:
    1. Load CSV
    2. Parse EWKB trajectory + trajectory_time  (once per track)
    3. Build TrackData container
    4. Run every registered FeatureSet
    5. Post-loop: attach co-track counts, fit/apply flock-size regressor
    6. Correlation pruning
    7. Save to disk (or return DataFrame for notebook use)
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from src.utils import (
    parse_ewkb_trajectory,
    TARGET_COL,
    TRACK_ID_COL,
    next_version_dir,
    PipelineLogger,
    prune_correlated_features,
)
from src.models import FlockSizeRegressor
from . import (
    get_feature_sets,
    TrackData,
    PrivilegedFeatures,
    add_ornithological_priors,
)

DROP_FEATURES = [  # used for residualization and then dropped as they encode temporal context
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
    "wx_sunset_sin",
    "wx_sunset_cos",
    "wx_hours_from_sunset",
    "wx_tide_level_cm",
    "wx_tide_rate_cmph",
    "wx_hours_since_high_tide",
    "wx_tide_sin",
    "wx_tide_cos",
    # Cross-family duplicate
    "kin_climb_segment_ratio",  # (kin_frac_ascending = kin_climb_segment_ratio, ρ=1.000)
    "kin_speed_3d_mean",  # ρ=0.984 with kin_gs_mean
    "kin_accel_max",  # ρ=0.913 with kin_accel_std
    # Audit Noise
    "rcs_db_iqr_concentration",
    "kin_step_norm",
    "rcs_db_kurtosis",
    "kin_climb_skewness",
    "kin_climb_asc_desc_ratio",  # TEMP LEAKER
    "rcs_autocorr_lag20",
    "rcs_peak_autocorr_lag",
    "kin_frac_above_500m",
    "rcs_frac_above_mean",
    # GEMINI - Covariate Shift drops
    # "kin_frac_above_200m_resid", # completely broken in test set
    "kin_heading_mean_cos",  # drifts due to season
    "kin_gs_mean",  # drift exposure, we have _resid
    "kin_gs_p95_resid"  # heavily drifting kinematic feature
    "kin_gs_mean_resid",  # KS=0.175 (Severe drift). We already have kin_gs_median_resid.
    "kin_gs_iqr_resid",  # KS=0.126 (Drift). We already have raw iqr and std_resid.
    "kin_alt_mean_resid",  # Redundant with kin_alt_max, causing attention dilution.
    "kin_turn_rate_mean",  # Since you are now using _resid for the eco index, drop the raw one.
    "kin_turn_rate_std",  # Drop raw, keep _resid.
    "kin_speed_3d_std",  # ρ=0.859 with kin_gs_iqr. Too collinear.
]

"""
    # Temporal leakers (F_date/F_class > 1.0) ! OUTDATED STILL INCLUDE YET
    "rcs_diff_max",
    "rcs_lin_cv",
    "kin_gs_cv",
    "kin_heading_mean_cos",
    "kin_climb_streak_desc_mean",
    "rcs_log_lin_range",
    "eco_flap_cruise_ratio",
    "wx_tailwind_fraction",
    "kin_gs_autocorr_lag1",
    "rcs_diff_std",
    "rcs_diff_mean",
    "kin_climb_max",
    "kin_climb_kurtosis",
    "rcs_db_std",
    "kin_climb_min",
    "kin_frac_ascending",
    "rcs_db_zscore_iqr",
    "rcs_db_iqr",
    "kin_mean_lon",
    "kin_alt_rel_position",
    "rcs_db_p75_rel",
    "kin_climb_streak_desc_max",
    "kin_mean_lat",
    "kin_gs_dominant_freq",
"""


# ── Helpers ──────────────────────────────────────────────────────────


def _parse_times(raw: str) -> List[float]:
    """Parse the trajectory_time column (JSON list of floats)."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return ast.literal_eval(raw)


def _build_track_data(row: pd.Series) -> TrackData:
    """Convert a single CSV row into a TrackData object."""
    points = parse_ewkb_trajectory(row["trajectory"])
    times = _parse_times(row["trajectory_time"])

    try:
        n_birds = float(row.get("n_birds_observed", float("nan")))
    except (ValueError, TypeError):
        n_birds = float("nan")

    track = TrackData(
        track_id=int(row[TRACK_ID_COL]),
        xs=[p[0] for p in points],
        ys=[p[1] for p in points],
        alts=[p[2] for p in points],
        rcss=[p[3] for p in points],
        lons=[p[4] for p in points],
        lats=[p[5] for p in points],
        times=times,
        timestamp_start=str(row["timestamp_start_radar_utc"]),
        timestamp_end=str(row["timestamp_end_radar_utc"]),
        radar_bird_size=str(row["radar_bird_size"]),
        airspeed=float(row["airspeed"]),
        min_z=float(row["min_z"]),
        max_z=float(row["max_z"]),
        n_birds_observed=n_birds,
        observer_position_hex=str(row.get("observer_position", "")),
        bird_species=str(row.get("bird_species", "")),
    )

    return track


def compute_features_for_track(track: TrackData, feature_sets) -> Dict[str, float]:
    """Run all registered feature sets on one track and merge results."""
    all_feats: Dict[str, float] = {TRACK_ID_COL: float(track.track_id)}
    for fset in feature_sets:
        all_feats.update(fset.compute(track))

    return all_feats


# ── Public API ───────────────────────────────────────────────────────


def build_feature_dataframe(
    input_path: str,
    *,
    include_target: bool = True,
    nrows: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    End-to-end: CSV → feature DataFrame (before flock-size imputation).

    Parameters
    ----------
    input_path : path to train.csv or test.csv
    include_target : if True and the target column exists, append it
    nrows : optional limit for debugging

    Returns
    -------
    (feat_df, raw_df)
    feat_df  — feature matrix, one row per track
    raw_df   — original CSV, needed for co-track counts and flock regressor
    """
    feature_sets = get_feature_sets()

    print(f"[build_features] Loading {input_path} …")

    raw_df = pd.read_csv(input_path, nrows=nrows)
    print(f"  → {len(raw_df)} rows, {len(raw_df.columns)} columns")

    has_target = TARGET_COL in raw_df.columns and include_target

    rows: List[Dict[str, float]] = []
    t0 = time.time()

    for idx, row in raw_df.iterrows():
        try:
            track = _build_track_data(row)
            feat_row = compute_features_for_track(track, feature_sets)

            # ── Metadata passthrough columns ────────────────────────
            # Not features — used for CV grouping downstream.
            # Must be filtered out before model.fit().
            if "primary_observation_id" in row.index:
                feat_row["meta_primary_obs_id"] = row["primary_observation_id"]

            if "timestamp_start_radar_utc" in row.index:
                feat_row["meta_timestamp_start"] = row["timestamp_start_radar_utc"]

            if has_target:
                feat_row[TARGET_COL] = row[TARGET_COL]

            rows.append(feat_row)
        except Exception as e:
            print(f"  [WARN] track {row.get(TRACK_ID_COL, '?')} failed: {e}")
            continue

        if (idx + 1) % 500 == 0:
            elapsed = time.time() - t0
            print(f"  … processed {idx + 1}/{len(raw_df)} tracks ({elapsed:.1f}s)")

    elapsed = time.time() - t0
    print(f"  → {len(rows)} tracks featurised in {elapsed:.1f}s")

    feat_df = pd.DataFrame(rows)
    feat_df[TRACK_ID_COL] = feat_df[TRACK_ID_COL].astype(int)

    # ── Post-loop: co-track counts ────────────────────────────────────
    # primary_observation_id is a train-only column, but co-track count
    # is a useful feature that can be derived from it on train and left
    # as NaN on test (where the column is absent).
    feat_df = PrivilegedFeatures.attach_cotrack_counts(feat_df, raw_df)

    n_feat = len([c for c in feat_df.columns if c not in (TRACK_ID_COL, TARGET_COL)])
    print(f"  → {n_feat} features extracted")

    return feat_df, raw_df


# ── CLI ──────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Build features from radar CSV.")
    parser.add_argument("--train", default="train.csv", help="Train CSV path")
    parser.add_argument("--test", default="test.csv", help="Test CSV path")
    parser.add_argument(
        "--features-dir",
        default="features",
        help="Base directory for versioned output (default: features/)",
    )
    parser.add_argument(
        "--nrows", type=int, default=None, help="Limit rows (for debugging)"
    )
    args = parser.parse_args()

    out_dir = next_version_dir(args.features_dir)

    with PipelineLogger(out_dir, "features.log") as log:

        # ── Phase 1: raw features ────────────────────────────────────
        log.section("Phase 1 — Raw feature extraction")
        train_feats, train_raw = build_feature_dataframe(
            args.train, include_target=True, nrows=args.nrows
        )
        test_feats, test_raw = build_feature_dataframe(
            args.test, include_target=False, nrows=args.nrows
        )

        # ── Phase 2: flock size imputation ───────────────────────────
        log.section("Phase 2 — Flock size regression (OOF on train, model on test)")
        fsr = FlockSizeRegressor(n_splits=5, seed=42)
        train_feats = fsr.fit_transform(train_feats, train_raw)
        test_feats = fsr.transform(test_feats)

        # ── Phase 3: Ornithological Priors & Residualization ────────────────────────
        train_feats, test_feats = add_ornithological_priors(
            train_feats, test_feats, tiers=[1, 2, 3], keep_raw=True
        )

        # ── Phase 3.5: Cross-family derived features ─────────────────
        # Wing loading proxy: ground speed / sqrt(body size).
        # Must come after residualization (needs kin_gs_median_resid)
        # and before drop/pruning (so it can be evaluated normally).
        for df in (train_feats, test_feats):
            # 1. Wing-loading proxy: Aerodynamic scaling (Speed / sqrt(RCS))
            df["eco_wing_loading_proxy"] = df["kin_gs_median_resid"] / np.sqrt(
                df["rcs_lin_median"].clip(lower=1e-3)
            )

            # 2. Flap-cruise interaction: Modulation depth * Speed smoothness
            df["eco_flap_cruise_ratio"] = df["rcs_lin_cv"] * df["kin_gs_autocorr_lag1"]

            # 3. Size-normalized turn rate: Separates small erratic birds from large soaring raptors
            df["eco_maneuverability_index"] = df["kin_turn_rate_mean_resid"] / np.sqrt(
                df["rcs_lin_median"].clip(lower=1e-3)
            )

            # 4. Wing-loading proxy using airspeed (more weather-invariant
            #    than the ground-speed version above)
            df["eco_wing_loading_airspeed"] = df["kin_airspeed_raw"] / np.sqrt(
                df["rcs_lin_median"].clip(lower=1e-3)
            )

        # ── Phase 4: drop blocklisted features ───────────────────────────
        for label, df in [("train", train_feats), ("test", test_feats)]:
            cols_to_drop = [c for c in DROP_FEATURES if c in df.columns]
            if cols_to_drop:
                df.drop(columns=cols_to_drop, inplace=True)
                print(f"  → [{label}] Dropped {len(cols_to_drop)} blocklisted features")

        # ── Phase 5: correlation pruning ─────────────────────────────
        log.section("Phase 3 — Correlation pruning")
        train_feats, test_feats = prune_correlated_features(
            train_feats,
            test_feats,
            threshold=0.90,
            audit_ranking_path="audit_report/h_feature_ranking.csv",
        )

        # ── Phase 6: save ────────────────────────────────────────────
        log.section("Phase 4 — Save")
        for stem, feat_df in [("train", train_feats), ("test", test_feats)]:
            out_path = out_dir / f"{stem}_features.csv"
            feat_df.to_csv(out_path, index=False)
            print(f"  Saved {stem} → {out_path}  shape={feat_df.shape}")
            if TARGET_COL in feat_df.columns:
                print(feat_df[TARGET_COL].value_counts().to_string(header=False))

        print(f"\n  Log written → {out_dir / 'pipeline.log'}")


if __name__ == "__main__":
    main()
