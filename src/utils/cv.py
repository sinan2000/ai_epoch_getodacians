"""
cv.py — Cross-validation split strategies for the bird radar classification task.

Three complementary CV strategies are provided, each probing a different
failure mode:

    1. StratifiedGroupKFold (SGKF) — primary tuning CV.
       Keeps flock members (same primary_observation_id) together while
       approximately preserving class ratios per fold.  Run with multiple
       seeds and average because sklearn's greedy group-assignment can
       produce suboptimal stratification.

    2. Leave-One-Date-Out (LODO) — temporal robustness diagnostic.
       Each fold validates on a single recording date.  Features that score
       well under SGKF but poorly under LODO are exploiting temporal
       patterns rather than bird-intrinsic physics, and should be dropped.

    3. Leave-One-Month-Out (LOMO) — aggressive distribution-shift test.
       Train on 3 of the 4 available months, validate on the 4th.  Mimics
       the train/test temporal gap (Dec, Feb, May absent from training).
       High variance is expected; use as a reality check, not for tuning.

Typical usage
-------------
    from src.cv import make_sgkf_splits, describe_splits

    # 1. Generate splits
    splits = make_sgkf_splits(df)

    # 2. ALWAYS verify per-class counts before a long training run!
    # If SGKF folds are entirely missing a rare class (like Cormorants),
    # change the `seeds` argument in make_sgkf_splits and regenerate.
    print(describe_splits(df, splits, "SGKF"))

    # 3. Train
    for fold, (tr, va) in enumerate(splits):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        ...

All functions return plain lists of (np.ndarray, np.ndarray) index pairs so
the output is framework-agnostic (works with pandas, numpy, XGBoost, etc.).
"""

from __future__ import annotations

import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import (
    CLASSES,
    GROUP_COL,
    SEED,
    TARGET_COL,
)

# Type alias for a list of (train_indices, val_indices) pairs.
SplitList = List[Tuple[np.ndarray, np.ndarray]]

# Minimum number of samples per class in a validation fold.
# Cormorants are the rarest class (~39 samples, 1.5 %).
# With 5 folds we expect ~7-8 per fold; we warn (not crash) below 2.
_MIN_VAL_SAMPLES = 2


# ── Internal helpers ─────────────────────────────────────────────────


def _check_fold_balance(
    df: pd.DataFrame,
    splits: SplitList,
    strategy_name: str,
) -> None:
    """
    Warn if any fold is missing a class or has fewer than _MIN_VAL_SAMPLES.

    Does not raise — an under-represented fold is diagnostically useful
    even if it makes per-class AP estimates noisy.
    """
    for fold, (_, val_idx) in enumerate(splits):
        counts = df.iloc[val_idx][TARGET_COL].value_counts()
        for cls in CLASSES:
            n = counts.get(cls, 0)
            if n == 0:
                warnings.warn(
                    f"[{strategy_name}] fold {fold}: class '{cls}' has 0 "
                    f"validation samples. If using SGKF, you MUST pass a different "
                    f"list of integers to the `seeds` argument to fix this biological imbalance.",
                    stacklevel=3,
                )
            elif n < _MIN_VAL_SAMPLES:
                warnings.warn(
                    f"[{strategy_name}] fold {fold}: class '{cls}' has only "
                    f"{n} validation sample(s) — AP estimate will be unreliable.",
                    stacklevel=3,
                )


def _require_columns(df: pd.DataFrame, *cols: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame is missing required columns: {missing}.  "
            f"Available: {list(df.columns)}"
        )


# ── Public API ───────────────────────────────────────────────────────


def make_sgkf_splits(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    seeds: List[int] | None = None,
    check_balance: bool = True,
) -> SplitList:
    """
    StratifiedGroupKFold splits averaged over multiple random seeds.

    sklearn's greedy group-assignment algorithm can produce suboptimal
    stratification (GitHub issue #24656), so we generate splits for each
    seed in *seeds* and return all of them concatenated.  The caller
    should average validation metrics across all returned folds.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain TARGET_COL and GROUP_COL columns.
    n_splits : int
        Number of CV folds per seed.  Default 5.
    seeds : list[int] | None
        Random seeds to use.  Defaults to [SEED, SEED+1, SEED+2] (3 seeds
        as recommended, giving 15 folds total). If warnings indicate missing
        classes in validation folds, change these integers (e.g., [43, 44, 45]).

    Returns
    -------
    List of (train_indices, val_indices) pairs — n_splits × len(seeds) total.
    """
    _require_columns(df, TARGET_COL, GROUP_COL)

    if seeds is None:
        seeds = [SEED, SEED + 1, SEED + 2]

    y = df[TARGET_COL].values
    groups = df[GROUP_COL].values
    X_dummy = np.zeros(len(df))  # sklearn splitters only need the length

    all_splits: SplitList = []

    for seed in seeds:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for train_idx, val_idx in sgkf.split(X_dummy, y=y, groups=groups):
            all_splits.append((train_idx, val_idx))

    if check_balance:
        _check_fold_balance(df, all_splits, f"SGKF-{n_splits}fold")

    return all_splits


def make_lodo_splits(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    check_balance: bool = True,
) -> SplitList:
    """
    Leave-One-Date-Out cross-validation.

    Each fold withholds all tracks from a single recording date.  This
    directly simulates the test scenario (unseen dates) and acts as a
    leakage detector: features that score well under SGKF but poorly here
    are exploiting date-level temporal patterns.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain TARGET_COL and a date column (*date_col*).
        The date column is derived from timestamp_start_radar_utc if not
        already present — pass the pre-processed DataFrame or derive it
        yourself before calling.
    date_col : str
        Name of the column containing the recording date (date-only, no time).
    check_balance : bool
        Warn if a held-out date has missing classes.

    Returns
    -------
    List of (train_indices, val_indices) pairs — one per unique date.

    Notes
    -----
    With 7 training dates this yields 7 folds.  Cormorants appear on only
    a subset of dates, so some folds will legitimately have zero Cormorant
    validation samples; the warning is informational.
    """
    # Derive date column from timestamp if not already present.
    if date_col not in df.columns:
        _require_columns(df, "timestamp_start_radar_utc")
        df = df.copy()
        df[date_col] = pd.to_datetime(df["timestamp_start_radar_utc"], utc=True).dt.date

    _require_columns(df, TARGET_COL, date_col)

    dates = sorted(df[date_col].unique())
    if len(dates) < 2:
        raise ValueError(f"LODO requires ≥ 2 unique dates; found {len(dates)}: {dates}")

    all_idx = np.arange(len(df))
    splits: SplitList = []

    for held_out_date in dates:
        mask = df[date_col].values == held_out_date
        val_idx = all_idx[mask]
        train_idx = all_idx[~mask]
        splits.append((train_idx, val_idx))

    if check_balance:
        _check_fold_balance(df, splits, "LODO")

    return splits


def make_lomo_splits(
    df: pd.DataFrame,
    *,
    month_col: str = "month",
    check_balance: bool = True,
) -> SplitList:
    """
    Leave-One-Month-Out cross-validation.

    Train on 3 of the 4 available months (Sep, Oct, Jan, Apr), validate on
    the 4th.  This is the most aggressive temporal-shift test and most
    closely mimics the test distribution (Dec, Feb, May absent from train).

    Expect high variance — January tends to be goose-heavy, September has
    peak songbird migration.  Use as a reality check and for feature
    selection, not for hyperparameter tuning.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain TARGET_COL.  Month is derived from
        timestamp_start_radar_utc if *month_col* is not already present.
    month_col : str
        Name of column containing integer month (1-12).
    check_balance : bool
        Warn for folds with very few per-class samples.

    Returns
    -------
    List of (train_indices, val_indices) pairs — one per unique month.
    """
    if month_col not in df.columns:
        _require_columns(df, "timestamp_start_radar_utc")
        df = df.copy()
        df[month_col] = pd.to_datetime(
            df["timestamp_start_radar_utc"], utc=True
        ).dt.month

    _require_columns(df, TARGET_COL, month_col)

    months = sorted(df[month_col].unique())
    if len(months) < 2:
        raise ValueError(
            f"LOMO requires ≥ 2 unique months; found {len(months)}: {months}"
        )

    all_idx = np.arange(len(df))
    splits: SplitList = []

    for held_out_month in months:
        mask = df[month_col].values == held_out_month
        val_idx = all_idx[mask]
        train_idx = all_idx[~mask]
        splits.append((train_idx, val_idx))

    if check_balance:
        _check_fold_balance(df, splits, "LOMO")

    return splits


def describe_splits(
    df: pd.DataFrame,
    splits: SplitList,
    strategy_name: str = "CV",
) -> pd.DataFrame:
    """
    Return a DataFrame summarising per-fold class counts.

    Useful for a quick sanity check before launching a long training run.

    Parameters
    ----------
    df : pd.DataFrame
        The same DataFrame that was passed to the split factory.
    splits : SplitList
        Output of any make_*_splits function.
    strategy_name : str
        Label used in the index for display purposes.

    Returns
    -------
    pd.DataFrame with shape (n_folds, n_classes) showing validation counts.

    Example
    -------
    >>> desc = describe_splits(df, make_lodo_splits(df), "LODO")
    >>> print(desc)
    """
    rows = []
    for fold, (_, val_idx) in enumerate(splits):
        counts = df.iloc[val_idx][TARGET_COL].value_counts()
        row = {cls: int(counts.get(cls, 0)) for cls in CLASSES}
        row["_total"] = len(val_idx)
        rows.append(row)

    index = pd.Index(
        [f"{strategy_name}-fold{i}" for i in range(len(splits))],
        name="fold",
    )
    return pd.DataFrame(rows, index=index)
