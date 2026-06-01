"""
ecological_priors.py — Corrected seasonal prior adjustment for radar bird classification.

## Key correction (March 2026 audit)
## ────────────────────────────────────
## The original multipliers conflated two different quantities:
##
##   1. FLUX multipliers  — how many absolute radar detections change per class
##                          (e.g., "Gulls 0.7-0.9× in winter" = fewer gulls fly)
##
##   2. SHARE multipliers — how the probability distribution shifts
##                          (e.g., Gulls go from 15% → 22% share in winter = 1.47×)
##
## Because total radar activity drops ~85-90% in winter, classes whose absolute
## flux drops only modestly (Gulls -20%, Waders -50%) actually INCREASE their
## share of detections. The original code used flux multipliers where share
## multipliers were needed, causing systematic errors:
##
##   - Gulls suppressed in winter (0.7×) when they should be boosted (1.47×)
##   - Songbirds insufficiently suppressed (0.5×, should be 0.2×)
##   - Gulls suppressed in spring (0.8×) when they should be boosted (1.87×)
##   - Waders over-boosted in both seasons
##
## Additionally, the "default" (Sep/Oct) multipliers were all 1.0, ignoring
## the massive training bias: Gulls = 57.8% in training vs 15% in reality.
##
## This corrected version provides:
##   - "ecological_absolute": full prior correction (training bias + seasonal shift)
##   - "ecological_relative": seasonal shift only (default=1.0)
##   - The original presets are preserved as "original_conservative"/"original_aggressive"
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Ordered class list (must match LabelEncoder order) ────────────
CLASSES = [
    "Birds of Prey",
    "Clutter",
    "Cormorants",
    "Ducks",
    "Geese",
    "Gulls",
    "Pigeons",
    "Songbirds",
    "Waders",
]

# ── Training distribution (2601 samples) ─────────────────────────
# This is the prior the model learned from the training data.
TRAIN_COUNTS = {
    "Birds of Prey": 108,  # 4.15%
    "Clutter": 84,  # 3.23%
    "Cormorants": 40,  # 1.54%
    "Ducks": 58,  # 2.23%
    "Geese": 83,  # 3.19%
    "Gulls": 1503,  # 57.79%  ← massively overrepresented vs reality (15%)
    "Pigeons": 122,  # 4.69%
    "Songbirds": 483,  # 18.57%
    "Waders": 120,  # 4.61%
}
_total = sum(TRAIN_COUNTS.values())
TRAIN_DIST = {k: v / _total for k, v in TRAIN_COUNTS.items()}

# ── Ecological target distributions (% of radar detections) ──────
# Based on OWEZ radar study, Eemshaven collision monitoring (2009-2014),
# Altenburg & Wymenga reports, Bureau Waardenburg radar data, and
# Sovon waterbird counts.
ECOLOGICAL_TARGETS = {
    # Sep/Oct: peak migration baseline
    "default": {
        "Birds of Prey": 4.0,
        "Clutter": 5.0,
        "Cormorants": 3.0,
        "Ducks": 5.0,
        "Geese": 8.0,
        "Gulls": 15.0,
        "Pigeons": 8.0,
        "Songbirds": 40.0,
        "Waders": 12.0,
    },
    # Dec/Feb: deep winter — geese dominate, songbird migration gone
    "winter": {
        "Birds of Prey": 3.0,
        "Clutter": 7.5,  # fraction rises as total activity drops
        "Cormorants": 3.5,
        "Ducks": 10.0,  # peak wintering Mallard, Pintail, Shelduck
        "Geese": 28.0,  # peak Barnacle, White-fronted, Bean, Greylag
        "Gulls": 22.0,  # share UP (0.7× flux but total drops 85-90%)
        "Pigeons": 5.0,  # no Oct migration, only feral
        "Songbirds": 8.0,  # only Starling murmurations + corvid roosts
        "Waders": 13.0,  # commuting roost flights persist
    },
    # May: spring passage + breeding season
    "spring": {
        "Birds of Prey": 5.6,  # Marsh Harrier returned, breeding
        "Clutter": 5.6,
        "Cormorants": 4.5,  # breeding season
        "Ducks": 3.4,  # winter visitors departed
        "Geese": 5.6,  # only late Barnacle + resident Greylag
        "Gulls": 28.1,  # breeding colony flights (BHG, terns, LBBG returned)
        "Pigeons": 7.9,  # some spring passage + feral
        "Songbirds": 22.5,  # spring migrants (Pipit, Swallow) + residents
        "Waders": 16.9,  # peak spring wader passage (Dunlin, etc.)
    },
}
# Normalize targets to exactly 100%
for k in ECOLOGICAL_TARGETS:
    total = sum(ECOLOGICAL_TARGETS[k].values())
    for cls in ECOLOGICAL_TARGETS[k]:
        ECOLOGICAL_TARGETS[k][cls] = ECOLOGICAL_TARGETS[k][cls] / total * 100


# ── Multiplier presets ────────────────────────────────────────────


def _compute_absolute_multipliers() -> dict:
    """Compute target / train_dist for each season."""
    presets = {}
    for season, targets in ECOLOGICAL_TARGETS.items():
        presets[season] = {}
        for cls in CLASSES:
            train_pct = TRAIN_DIST[cls] * 100
            presets[season][cls] = round(targets[cls] / train_pct, 2)
    return presets


def _compute_relative_multipliers() -> dict:
    """Compute seasonal shift only (default=1.0)."""
    default_targets = ECOLOGICAL_TARGETS["default"]
    presets = {"default": {c: 1.0 for c in CLASSES}}
    for season in ["winter", "spring"]:
        presets[season] = {}
        for cls in CLASSES:
            presets[season][cls] = round(
                ECOLOGICAL_TARGETS[season][cls] / default_targets[cls], 2
            )
    return presets


MULTIPLIER_PRESETS = {
    # ── RECOMMENDED: full Bayesian prior correction ──
    # Corrects both training bias AND seasonal shift.
    # Use when: model outputs reflect training distribution.
    "ecological_absolute": _compute_absolute_multipliers(),
    # ── Alternative: seasonal shift only ──
    # Default = 1.0; only corrects seasonal differences.
    # Use when: model has been calibrated/resampled to match Sep/Oct reality.
    "ecological_relative": _compute_relative_multipliers(),
    # ── Original presets (preserved for comparison) ──
    "original_conservative": {
        "default": {c: 1.0 for c in CLASSES},
        "winter": {
            "Birds of Prey": 0.7,
            "Clutter": 1.2,
            "Cormorants": 1.0,
            "Ducks": 3.0,
            "Geese": 3.5,
            "Gulls": 0.7,
            "Pigeons": 0.7,
            "Songbirds": 0.5,
            "Waders": 1.8,
        },
        "spring": {
            "Birds of Prey": 1.2,
            "Clutter": 1.0,
            "Cormorants": 1.5,
            "Ducks": 0.2,
            "Geese": 0.4,
            "Gulls": 0.8,
            "Pigeons": 0.8,
            "Songbirds": 1.2,
            "Waders": 2.5,
        },
    },
    "original_aggressive": {
        "default": {c: 1.0 for c in CLASSES},
        "winter": {
            "Birds of Prey": 0.5,
            "Clutter": 1.0,
            "Cormorants": 1.0,
            "Ducks": 3.5,
            "Geese": 3.5,
            "Gulls": 1.0,
            "Pigeons": 1.0,
            "Songbirds": 0.3,
            "Waders": 1.5,
        },
        "spring": {
            "Birds of Prey": 1.5,
            "Clutter": 1.0,
            "Cormorants": 2.0,
            "Ducks": 0.1,
            "Geese": 0.2,
            "Gulls": 1.0,
            "Pigeons": 1.0,
            "Songbirds": 1.5,
            "Waders": 3.0,
        },
    },
}

# ── Month → season mapping ───────────────────────────────────────
MONTH_TO_SEASON = {
    "2023-09": "default",
    "2023-10": "default",
    "2023-12": "winter",
    "2024-01": "winter",  # CHANGED: Jan IS winter, not default
    "2024-02": "winter",
    "2024-04": "spring",  # CHANGED: Apr is closer to spring ecology
    "2024-05": "spring",
}

# ── Pseudo-label rejection threshold ─────────────────────────────
PSEUDO_REJECT_THRESHOLD = 0.4


def _get_months(df: pd.DataFrame) -> pd.Series:
    """Extract YYYY-MM strings from whichever timestamp column exists."""
    for col in ["meta_timestamp_start", "timestamp_start_radar_utc"]:
        if col in df.columns:
            return pd.to_datetime(df[col], utc=True).dt.strftime("%Y-%m")
    raise ValueError(f"No timestamp column found. Available: {list(df.columns)}")


def apply_ecological_priors(
    proba: np.ndarray,
    test_df: pd.DataFrame,
    preset: str = "ecological_absolute",
    custom_multipliers: dict | None = None,
) -> np.ndarray:
    """
    Apply seasonal ecological prior adjustment to probability matrix.

    Args:
        proba: (n_samples, 9) probability array, columns in CLASSES order
        test_df: test DataFrame with a timestamp column
        preset: one of the MULTIPLIER_PRESETS keys
        custom_multipliers: optional override dict (same structure as presets)

    Returns:
        adjusted: (n_samples, 9) re-normalized probability array
    """
    multipliers = custom_multipliers or MULTIPLIER_PRESETS[preset]
    months = _get_months(test_df)

    adjusted = proba.copy()
    for i in range(len(proba)):
        season = MONTH_TO_SEASON.get(months.iloc[i], "default")
        mults = multipliers[season]
        mult_array = np.array([mults[c] for c in CLASSES])

        row = adjusted[i] * mult_array
        row_sum = row.sum()
        if row_sum > 0:
            adjusted[i] = row / row_sum

    return adjusted


def get_ecological_plausibility(
    test_df: pd.DataFrame,
    class_names: list[str],
    preset: str = "ecological_absolute",
    reject_threshold: float = PSEUDO_REJECT_THRESHOLD,
) -> np.ndarray:
    """
    Return a boolean mask (n_samples, n_classes) indicating whether each
    class is ecologically plausible for each test row month.
    """
    multipliers = MULTIPLIER_PRESETS[preset]
    months = _get_months(test_df)

    n_samples = len(test_df)
    n_classes = len(class_names)
    plausible = np.ones((n_samples, n_classes), dtype=bool)

    for i in range(n_samples):
        season = MONTH_TO_SEASON.get(months.iloc[i], "default")
        mults = multipliers[season]
        for j, cls in enumerate(class_names):
            if mults.get(cls, 1.0) <= reject_threshold:
                plausible[i, j] = False

    return plausible


def summarize_adjustments(
    original: np.ndarray,
    adjusted: np.ndarray,
    test_df: pd.DataFrame,
    class_names: list[str],
) -> None:
    """Print before/after summary of ecological prior adjustment."""
    months = _get_months(test_df)

    print("\n── Ecological Prior Adjustment Summary ──────────────────")
    for season_label, season_months in [
        ("Sep/Oct (default)", ["2023-09", "2023-10"]),
        ("Winter (Dec/Jan/Feb)", ["2023-12", "2024-01", "2024-02"]),
        ("Spring (Apr/May)", ["2024-04", "2024-05"]),
    ]:
        mask = months.isin(season_months)
        n = mask.sum()
        if n == 0:
            continue

        print(f"\n  {season_label} ({n} rows):")
        hdr = "  {:<25s}  {:>8s}  {:>8s}  {:>8s}  {:>8s}".format(
            "Class", "Before", "After", "Delta", "Target"
        )
        print(hdr)
        sep = (
            "  "
            + "-" * 25
            + "  "
            + "-" * 8
            + "  "
            + "-" * 8
            + "  "
            + "-" * 8
            + "  "
            + "-" * 8
        )
        print(sep)

        # Determine target for display
        if "default" in season_label.lower() or "sep" in season_label.lower():
            target_key = "default"
        elif "winter" in season_label.lower():
            target_key = "winter"
        else:
            target_key = "spring"

        for j, cls in enumerate(class_names):
            before = original[mask, j].mean()
            after = adjusted[mask, j].mean()
            delta = after - before
            target = ECOLOGICAL_TARGETS[target_key][cls] / 100
            sign = "+" if delta > 0 else ""
            print(
                f"  {cls:<25s}  {before:8.4f}  {after:8.4f}  "
                f"{sign}{delta:8.4f}  {target:8.4f}"
            )
