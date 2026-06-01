"""
post_process.py — Residualization, normalization & ornithological priors.

Slot: Phase 2.5 in build_features.py (after raw feature extraction,
      before correlation pruning).

Design principle:
    All transformations are FIT ON TRAIN, APPLIED TO BOTH train and test.
    The blocklisted weather columns (wx_temp_c, wx_pressure_hpa, etc.)
    are used as REGRESSORS here — they are consumed during preprocessing
    and never enter the model as features themselves.

The pipeline is tiered so you can enable/disable tiers independently
and measure the adversarial AUC + LODO gap after each tier:

    Tier 1: Kinematic residualization (speed, altitude, step length)
            — biggest expected impact, these shift most with wind/season.
    Tier 2: RCS residualization (absolute RCS level shifts with atmosphere)
            — moderate impact, do if adversarial AUC still high after Tier 1.
    Tier 3: Reserved for future features if needed.

Usage in build_features.py:
    from .post_process import add_ornithological_priors
    train_feats, test_feats = add_ornithological_priors(
        train_feats, test_feats,
        tiers=[1, 2],          # which tiers to run
        keep_raw=True,         # keep original features alongside _resid versions
    )
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════════
#  Configuration: which features to residualize against what
# ══════════════════════════════════════════════════════════════════════

# Tier 1 — Kinematic features residualized against wind components.
# These are the features where absolute values shift most across dates
# because of wind direction/speed and seasonal altitude preferences.
#
# Regressors: wx_tailwind_ms, wx_crosswind_ms
# (these are the "protected physics" weather features you already keep)
#
# We DON'T use wx_temp_c or wx_pressure_hpa as regressors for kinematics
# because their effect on bird speed is indirect and weak — wind is the
# dominant confound for kinematic features.

TIER1_TARGETS = [
    # Ground speed features — directly contaminated by wind
    "kin_gs_mean",
    "kin_gs_std",
    "kin_gs_max",
    "kin_gs_median",
    "kin_gs_p05",
    "kin_gs_p95",
    "kin_gs_iqr",
    "kin_step_mean_m",  # step length = speed × dt, same confound
    # Distance features — scaled by wind assistance over time
    "kin_total_dist_m",
    "kin_net_disp_m",
    # Track shape features — crosswinds inflate corrective turning
    "kin_turn_rate_mean",
    "kin_turn_rate_std",
    "kin_katz_fd",
]

TIER1_REGRESSORS = [
    "wx_tailwind_ms",
    "wx_crosswind_ms",
]

# Tier 2 — RCS features residualized against atmospheric conditions.
# Absolute RCS levels shift with temperature (affects radar propagation),
# humidity (affects attenuation), and pressure (affects refractivity).

TIER2_TARGETS = [
    "rcs_db_median",
    "rcs_db_p25",
    "rcs_db_p75",
    "rcs_db_p95",
    "rcs_db_mean",
    "rcs_lin_mean_db",
    "rcs_db_max",
    "rcs_db_min",
]

# These regressors are the blocklisted weather features used ONLY for
# regression, never as model inputs.  They must be present in the
# DataFrame when this function runs.
TIER2_REGRESSORS = [
    "wx_temp_c",
    "wx_pressure_hpa",
    "wx_rel_humidity_pct",
]

TIER3_TARGETS = [
    "kin_alt_mean",
    "kin_alt_std",
    "kin_alt_max",
    "kin_min_z",
    "kin_max_z",
    "kin_z_range",
    "kin_frac_above_200m",
]

TIER3_REGRESSORS = ["wx_hours_from_sunset", "wx_sunset_cos", "wx_temp_c"]

# ══════════════════════════════════════════════════════════════════════
#  Core residualization engine
# ══════════════════════════════════════════════════════════════════════


def _fit_ols(X: np.ndarray, y: np.ndarray) -> Optional[np.ndarray]:
    """
    Fit OLS: y = X @ beta.  X should already include an intercept column.
    Returns beta vector or None if the fit fails.
    """
    try:
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        return beta
    except np.linalg.LinAlgError:
        return None


def _residualize_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    targets: List[str],
    regressors: List[str],
    suffix: str = "_resid",
    min_valid: int = 30,
    keep_raw: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    For each target feature, regress it against the regressors (fit on train),
    then store the residual as a new column.

    Parameters
    ----------
    train_df, test_df : DataFrames with both target and regressor columns.
    targets : feature columns to residualize.
    regressors : columns to regress out (the "confounders").
    suffix : appended to create the new column name.
    min_valid : minimum number of valid (non-NaN) rows to attempt fit.
    keep_raw : if True, keep original columns alongside _resid versions.
               if False, replace originals with residualized versions.

    Returns
    -------
    (train_df, test_df, fit_report)
    fit_report: dict mapping target → {"r2": float, "beta": list, "status": str}
    """
    fit_report = {}

    # Check which regressors are actually available
    available_regs = [r for r in regressors if r in train_df.columns]
    if not available_regs:
        print(
            f"    [residualize] WARNING: no regressors found in DataFrame. "
            f"Looked for: {regressors}"
        )
        for t in targets:
            fit_report[t] = {"status": "skipped_no_regressors", "r2": None}
        return train_df, test_df, fit_report

    for target in targets:
        if target not in train_df.columns:
            fit_report[target] = {"status": "skipped_missing", "r2": None}
            continue

        # Build train design matrix (intercept + regressors)
        mask = train_df[target].notna()
        for reg in available_regs:
            mask &= train_df[reg].notna()

        n_valid = mask.sum()
        if n_valid < min_valid:
            fit_report[target] = {
                "status": f"skipped_too_few_valid ({n_valid})",
                "r2": None,
            }
            # Still create the column (as NaN or copy of original)
            new_col = target + suffix
            for df in (train_df, test_df):
                if target in df.columns:
                    df[new_col] = df[target].copy()
            continue

        X_train = np.column_stack(
            [np.ones(n_valid)] + [train_df.loc[mask, r].values for r in available_regs]
        )
        y_train = train_df.loc[mask, target].values

        beta = _fit_ols(X_train, y_train)
        if beta is None:
            fit_report[target] = {"status": "ols_failed", "r2": None}
            new_col = target + suffix
            for df in (train_df, test_df):
                if target in df.columns:
                    df[new_col] = df[target].copy()
            continue

        # Compute R² of the regression (how much variance we're removing)
        y_pred_train = X_train @ beta
        ss_res = np.sum((y_train - y_pred_train) ** 2)
        ss_tot = np.sum((y_train - y_train.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        fit_report[target] = {
            "status": "ok",
            "r2": round(r2, 4),
            "beta": [round(b, 6) for b in beta.tolist()],
            "n_valid": int(n_valid),
        }

        # Apply to both DataFrames
        new_col = target + suffix
        for df in (train_df, test_df):
            if target not in df.columns:
                continue

            # Build prediction for all rows (NaN where regressors missing)
            reg_vals = []
            for r in available_regs:
                if r in df.columns:
                    reg_vals.append(df[r].fillna(0.0).values)
                else:
                    reg_vals.append(np.zeros(len(df)))

            X_all = np.column_stack([np.ones(len(df))] + reg_vals)
            predicted = X_all @ beta
            residual = df[target].values - predicted

            # Where regressors were NaN, fall back to raw value
            # (the residual is meaningless without the confounders)
            reg_missing = pd.Series(False, index=df.index)
            for r in available_regs:
                if r in df.columns:
                    reg_missing |= df[r].isna()

            residual_series = pd.Series(residual, index=df.index)
            residual_series[reg_missing] = df.loc[reg_missing, target]

            # Also preserve NaN where the target itself was NaN
            residual_series[df[target].isna()] = np.nan

            df[new_col] = residual_series

            if not keep_raw:
                df.drop(columns=[target], inplace=True)

    return train_df, test_df, fit_report


# ══════════════════════════════════════════════════════════════════════
#  Main entry point (replaces old add_ornithological_priors)
# ══════════════════════════════════════════════════════════════════════


def add_ornithological_priors(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tiers: Optional[List[int]] = None,
    keep_raw: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Residualize features, add derived features, and apply ecological priors.

    Parameters
    ----------
    train_df, test_df : feature DataFrames from Phase 1+2.
    tiers : which residualization tiers to run. Default [1] (conservative).
            Set to [1, 2] to also residualize RCS features.
    keep_raw : if True, keep original features alongside _resid versions.
               The model gets BOTH, and correlation pruning in Phase 3
               will handle redundancy. If False, originals are replaced.

    Returns
    -------
    (train_df, test_df) with new _resid columns added.
    """
    if tiers is None:
        tiers = [1]  # conservative default — start with kinematics only

    train_df = train_df.copy()
    test_df = test_df.copy()

    # ── Tier 1: Kinematic residualization against wind ────────────
    if 1 in tiers:
        print("  [post_process] Tier 1: Residualizing kinematics against wind...")
        train_df, test_df, report = _residualize_features(
            train_df,
            test_df,
            targets=TIER1_TARGETS,
            regressors=TIER1_REGRESSORS,
            suffix="_resid",
            keep_raw=keep_raw,
        )
        _print_report("Tier 1 (kinematics ~ wind)", report)

    # ── Tier 2: RCS residualization against atmosphere ────────────
    if 2 in tiers:
        print("  [post_process] Tier 2: Residualizing RCS against atmosphere...")

        # Check if the blocklisted weather regressors are still present.
        # If DROP_FEATURES already removed them, we can't run Tier 2.
        missing_regs = [r for r in TIER2_REGRESSORS if r not in train_df.columns]
        if missing_regs:
            print(
                f"    WARNING: Tier 2 regressors missing (already dropped?): "
                f"{missing_regs}"
            )
            print(f"    → To use Tier 2, move DROP_FEATURES to AFTER Phase 2.5")
            print(f"    → Skipping Tier 2.")
        else:
            train_df, test_df, report = _residualize_features(
                train_df,
                test_df,
                targets=TIER2_TARGETS,
                regressors=TIER2_REGRESSORS,
                suffix="_resid",
                keep_raw=keep_raw,
            )
            _print_report("Tier 2 (RCS ~ atmosphere)", report)

    if 3 in tiers:
        print("  [post_process] Tier 3: Residualizing Kinematics against tidal...")

        # Check if the blocklisted weather regressors are still present.
        # If DROP_FEATURES already removed them, we can't run Tier 3.
        missing_regs = [r for r in TIER3_REGRESSORS if r not in train_df.columns]
        if missing_regs:
            print(
                f"    WARNING: Tier 3 regressors missing (already dropped?): "
                f"{missing_regs}"
            )
            print(f"    → To use Tier 3, move DROP_FEATURES to AFTER Phase 2.5")
            print(f"    → Skipping Tier 3.")
        else:
            train_df, test_df, report = _residualize_features(
                train_df,
                test_df,
                targets=TIER3_TARGETS,
                regressors=TIER3_REGRESSORS,
                suffix="_resid",
                keep_raw=keep_raw,
            )
            _print_report("Tier 3 (Kin ~ tidal)", report)

    return train_df, test_df


# ══════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════


def _print_report(tier_name: str, report: dict) -> None:
    """Pretty-print the residualization fit report."""
    print(f"\n    {'Feature':<30s}  {'Status':<12s}  {'R²':>6s}  Note")
    print(f"    {'─'*30}  {'─'*12}  {'─'*6}  {'─'*30}")
    for feat, info in report.items():
        status = info["status"]
        r2 = f"{info['r2']:.4f}" if info["r2"] is not None else "  -   "
        note = ""
        if info["r2"] is not None:
            if info["r2"] > 0.3:
                note = "← strong confound removed"
            elif info["r2"] > 0.1:
                note = "← moderate confound removed"
            else:
                note = "← weak confound (residual ≈ raw)"
        print(f"    {feat:<30s}  {status:<12s}  {r2:>6s}  {note}")
    print()
