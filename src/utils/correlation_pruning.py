"""
correlation_pruning.py — Family-aware correlation pruning for TabPFN.

Key insight: features within the same physical measurement family (e.g. rcs_db_*)
are genuinely redundant — they measure the same thing differently. Features across
families that happen to correlate (e.g. kin_duration_s ↔ rcs_spectral_entropy)
capture different physics and should BOTH survive.

Strategy:
    1. Group features by prefix family (rcs_db_, kin_gs_, kin_climb_, etc.)
    2. Within each family: prune pairs with |corr| >= threshold, keeping
       the feature with the higher audit composite score
    3. Across families: only LOG high correlations as [INFO], never drop
    4. Apply the same column mask to test_df

Retention criterion: audit composite score from h_feature_ranking.csv
(factors in discriminability, temporal safety, and shift stability).
Falls back to mutual information if no audit file is provided.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_SKIP_PREFIXES = ("meta_",)
_SKIP_COLS = {"track_id", "bird_group"}

# ── Cross-family aliases ─────────────────────────────────────────
# Maps raw prefix → canonical family name.
# Features in aliased families get pruned against each other,
# so rcs_lin_p05 competes with rcs_db_p05 (same physical axis: RCS level).
#
# Verified by Spearman ρ > 0.94 between representative members.
FAMILY_ALIASES: dict[str, str] = {
    # Altitude: kin_alt, kin_min, kin_max, kin_z all measure flight altitude
    "kin_min": "kin_alt",  # kin_min_z = kin_alt_min (ρ=1.000)
    "kin_max": "kin_alt",  # kin_max_z = kin_alt_max (ρ=1.000)
    "kin_z": "kin_alt",  # kin_z_range = kin_alt_range (ρ=1.000)
    # Trajectory complexity: straightness, sinuosity, katz_fd, heading_circ_std
    # all measure "how non-straight is the path" (ρ=0.95–1.00 between them)
    "kin_straightness": "kin_trajectory_shape",
    "kin_sinuosity": "kin_trajectory_shape",
    "kin_katz": "kin_trajectory_shape",
    "kin_heading": "kin_trajectory_shape",
    # RCS in linear scale = RCS in dB scale (different units, same measurement)
    "rcs_lin": "rcs_db",  # rcs_db_p05 = rcs_lin_p05 (ρ=1.000)
    "rcs_log": "rcs_db",  # rcs_log_lin_std = rcs_db_std (ρ=1.000)
    # Track length: n_points ≈ duration_s at 1 Hz (ρ=0.989)
    "kin_n": "kin_duration",
    # Displacement & area: total_dist ↔ hull_area (ρ=0.942)
    "kin_hull": "kin_total",
    # wx_gs_airspeed_ratio = kin_airspeed_ratio (ρ=1.000)
    "wx_gs": "kin_airspeed",
}


def _candidate_cols(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c not in _SKIP_COLS
        and not any(c.startswith(p) for p in _SKIP_PREFIXES)
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def _get_family(feature: str) -> str:
    """
    Extract the prefix family from a feature name, applying aliases.
    Strips _resid suffix first so that raw and residualized versions
    are in the same family (e.g. kin_gs_median and kin_gs_median_resid
    both map to kin_gs).
    """
    base = feature
    while base.endswith("_resid"):
        base = base[: -len("_resid")]

    parts = base.split("_")
    if len(parts) >= 2:
        raw_prefix = parts[0] + "_" + parts[1]
    else:
        raw_prefix = parts[0]

    # Apply alias mapping
    return FAMILY_ALIASES.get(raw_prefix, raw_prefix)


def _load_audit_scores(path: str | Path) -> dict[str, float]:
    """Load composite scores from h_feature_ranking.csv."""
    df = pd.read_csv(path)
    return dict(zip(df["feature"], df["composite"]))


def _compute_mi_scores(
    train_df: pd.DataFrame,
    cols: list[str],
    verbose: bool,
) -> dict[str, float]:
    """Fallback: compute MI scores if no audit ranking available."""
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import LabelEncoder

    target_col = "bird_group"
    if target_col not in train_df.columns:
        if verbose:
            print("[corr_prune] No target & no audit — using variance as fallback")
        variances = train_df[cols].var()
        return dict(zip(cols, variances.values))

    le = LabelEncoder()
    y = le.fit_transform(train_df[target_col].values)
    X = train_df[cols].fillna(0.0)
    mi = mutual_info_classif(X, y, random_state=42, n_neighbors=5)

    if verbose:
        print("[corr_prune] Using MI scores (no audit ranking provided)")
    return dict(zip(cols, mi))


def prune_correlated_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    threshold: float = 0.90,
    audit_ranking_path: Optional[str | Path] = None,
    feature_subset: Optional[list[str]] = None,
    cross_family_log_threshold: float = 0.85,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Family-aware correlation pruning.

    Within each prefix family: prune pairs above threshold, keeping the
    feature with the higher audit composite score.

    Across families: only log pairs above cross_family_log_threshold
    as informational warnings — never drop.

    Parameters
    ----------
    threshold : Spearman |r| for within-family pruning.
    audit_ranking_path : Path to h_feature_ranking.csv.
    feature_subset : If provided, only consider these features.
    cross_family_log_threshold : |r| above which cross-family pairs
        are logged as warnings.

    Returns
    -------
    (train_df, test_df) with redundant within-family features removed.
    """
    # ── Determine columns ─────────────────────────────────────────
    if feature_subset is not None:
        cols = [c for c in feature_subset if c in train_df.columns]
    else:
        cols = _candidate_cols(train_df)

    if verbose:
        print(f"[corr_prune] Checking {len(cols)} features (threshold={threshold})")

    # ── Load retention scores ─────────────────────────────────────
    scores: dict[str, float] = {}
    if audit_ranking_path is not None:
        path = Path(audit_ranking_path)
        if path.exists():
            scores = _load_audit_scores(path)
            matched = sum(1 for c in cols if c in scores)
            if verbose:
                print(
                    f"[corr_prune] Loaded audit composite scores "
                    f"({matched}/{len(cols)} matched)"
                )

    if not scores:
        scores = _compute_mi_scores(train_df, cols, verbose)

    # ── Group features by family ──────────────────────────────────
    families: dict[str, list[str]] = defaultdict(list)
    for c in cols:
        families[_get_family(c)].append(c)

    if verbose:
        multi = {k: v for k, v in families.items() if len(v) > 1}
        print(
            f"[corr_prune] {len(families)} families, " f"{len(multi)} with 2+ members"
        )

    # ── Compute correlation matrix ────────────────────────────────
    n_sample = min(len(train_df), 2000)
    sample = train_df[cols].sample(n_sample, random_state=42)
    corr = sample.rank().corr().abs()

    # ── Within-family pruning ─────────────────────────────────────
    to_drop: set[str] = set()
    drop_reason: dict[str, tuple[str, float, str]] = {}

    for family, members in families.items():
        if len(members) < 2:
            continue

        # Sort by composite score descending — process best first
        members_sorted = sorted(members, key=lambda f: scores.get(f, 0.0), reverse=True)

        for i, f1 in enumerate(members_sorted):
            if f1 in to_drop:
                continue
            for j in range(i + 1, len(members_sorted)):
                f2 = members_sorted[j]
                if f2 in to_drop:
                    continue
                if f1 not in corr.columns or f2 not in corr.columns:
                    continue

                rho = corr.loc[f1, f2]
                if rho >= threshold:
                    # f1 has higher score (sorted), so f2 is the loser
                    to_drop.add(f2)
                    drop_reason[f2] = (f1, rho, family)

    if verbose and to_drop:
        print(f"\n[corr_prune] WITHIN-FAMILY drops ({len(to_drop)} features):")
        by_family: dict[str, list] = defaultdict(list)
        for loser, (winner, rho, fam) in drop_reason.items():
            by_family[fam].append((loser, winner, rho))

        for fam in sorted(by_family.keys()):
            drops = by_family[fam]
            surviving = [m for m in families[fam] if m not in to_drop]
            print(f"\n  [{fam}] {len(families[fam])} → {len(surviving)} features")
            print(f"  Surviving: {surviving}")
            for loser, winner, rho in sorted(drops, key=lambda x: x[2], reverse=True):
                ls = scores.get(loser, 0)
                ws = scores.get(winner, 0)
                print(
                    f"    DROP {loser:<40} (score={ls:>6.1f}) "
                    f"ρ={rho:.3f} → KEEP {winner} ({ws:.1f})"
                )

    # ── Cross-family logging ──────────────────────────────────────
    if verbose:
        cross_pairs = []
        remaining = [c for c in cols if c not in to_drop]
        for i, f1 in enumerate(remaining):
            for j, f2 in enumerate(remaining):
                if j <= i:
                    continue
                if f1 not in corr.columns or f2 not in corr.columns:
                    continue
                fam1, fam2 = _get_family(f1), _get_family(f2)
                if fam1 == fam2:
                    continue
                rho = corr.loc[f1, f2]
                if rho >= cross_family_log_threshold:
                    cross_pairs.append((f1, f2, rho, fam1, fam2))

        if cross_pairs:
            cross_pairs.sort(key=lambda x: x[2], reverse=True)
            print(
                f"\n[corr_prune] CROSS-FAMILY correlations "
                f"(ρ>{cross_family_log_threshold}, INFO only — not dropped):"
            )
            for f1, f2, rho, fam1, fam2 in cross_pairs[:30]:
                print(f"    {f1:<35} ↔ {f2:<35} ρ={rho:.3f}  " f"({fam1} × {fam2})")

    # ── Summary ───────────────────────────────────────────────────
    remaining = [c for c in cols if c not in to_drop]
    if verbose:
        print(
            f"\n[corr_prune] Final: {len(cols)} → {len(remaining)} features "
            f"(dropped {len(to_drop)} within-family redundancies)"
        )

    # ── Apply ─────────────────────────────────────────────────────
    keep = [c for c in train_df.columns if c not in to_drop]
    test_keep = [c for c in keep if c in test_df.columns]
    return train_df[keep], test_df[test_keep]
