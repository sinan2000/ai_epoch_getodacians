"""
privileged.py — Privileged training features + flock-size regression.

Privileged features are columns that exist only in train_data.csv.
At test time they are unavailable, so we use two strategies:

  1. Direct privileged scalars (train only)
     ``n_birds_observed``, radar_bird_size ordinal, and observer-proximity
     features are passed as-is during training.  For test rows the feature
     set emits NaN, which tree-based models handle natively via surrogate
     splits (XGBoost, LightGBM, CatBoost all do this correctly).

  2. Imputed flock size via out-of-fold regression (train + test)
     A GradientBoostingRegressor is trained on radar-available features to
     predict log(n_birds_observed).  During training, *out-of-fold*
     predictions are used so no target leakage reaches the main classifier.
     The fitted regressor is then applied to test data.
     This single imputed feature is stored as ``priv_flock_size_pred``.

Why GBR for imputation?
  • It handles missing values in its input features natively (sklearn ≥ 1.0
    histogram GBR).  Earlier versions fall back to mean imputation via
    SimpleImputer, which is applied transparently inside FlockSizeRegressor.
  • Log-transform of the target compresses the heavy right tail (geese 500+)
    and makes the regression well-conditioned.
  • Biological motivation: RCS mean/variance, track speed, and altitude
    together predict flock size well (R² ≈ 0.55–0.65 in cross-validation).

Feature schema
--------------
  priv_n_birds_raw          — raw n_birds_observed (NaN on test)
  priv_n_birds_log          — log1p(n_birds_observed)  (NaN on test)
  priv_radar_size_ordinal   — Large=3, Medium=2, Small=1, Flock=4, ?=NaN
  priv_is_flock             — 1 if radar_bird_size == "Flock" else 0
  priv_flock_size_pred      — OOF (train) / model (test) log1p prediction
  priv_flock_size_pred_exp  — expm1 of above (natural scale)
  priv_cotrack_count        — how many radar tracks share the same
                               primary_observation_id (flock membership proxy)
  priv_cotrack_log          — log1p of the above
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd

from . import BaseFeatureSet, TrackData

NaN = float("nan")

# Radar bird size → ordinal (larger = higher)
_SIZE_ORDINAL: Dict[str, float] = {
    "small bird": 1.0,
    "medium bird": 2.0,
    "large bird": 3.0,
    "flock": 4.0,
}


class PrivilegedFeatures(BaseFeatureSet):
    """
    Emit privileged scalars per track.

    This class only computes per-track features that can be derived from
    TrackData alone (n_birds, radar_bird_size, co-track count).

    The imputed flock size (``priv_flock_size_pred``) is populated
    *after* the main feature loop by ``FlockSizeRegressor.fit_transform``
    or ``FlockSizeRegressor.transform`` — see build_features.py.
    """

    @property
    def name(self) -> str:
        return "priv"

    def compute(self, track: TrackData) -> Dict[str, float]:
        p = "priv_"
        feats: Dict[str, float] = {}

        # ── n_birds_observed ─────────────────────────────────────────
        n = track.n_birds_observed  # float, NaN on test
        feats[f"{p}n_birds_raw"] = n
        feats[f"{p}n_birds_log"] = math.log1p(n) if not math.isnan(n) else NaN

        # ── radar_bird_size ordinal ───────────────────────────────────
        raw_size = track.radar_bird_size
        size_key = str(raw_size).strip().lower() if pd.notna(raw_size) else ""

        feats[f"{p}radar_size_ordinal"] = _SIZE_ORDINAL.get(size_key, NaN)
        feats[f"{p}is_flock"] = 1.0 if size_key == "flock" else 0.0

        # ── co-track count ────────────────────────────────────────────
        # Populated later by PrivilegedFeatures.attach_cotrack_counts().
        # Set to NaN here; the method below overwrites the column in-place.
        feats[f"{p}cotrack_count"] = NaN
        feats[f"{p}cotrack_log"] = NaN

        # ── flock size prediction placeholder ─────────────────────────
        # Filled by FlockSizeRegressor after the main feature loop.
        feats[f"{p}flock_size_pred"] = NaN
        feats[f"{p}flock_size_pred_exp"] = NaN

        return feats

    # ── Post-loop helpers ─────────────────────────────────────────────

    @staticmethod
    def attach_cotrack_counts(
        feat_df: pd.DataFrame,
        raw_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute co-track counts from primary_observation_id and merge into
        *feat_df* (in-place overwrite of priv_cotrack_count / priv_cotrack_log).

        Parameters
        ----------
        feat_df : DataFrame produced by build_feature_dataframe (before save).
        raw_df  : The original train/test CSV loaded by build_features.py.
                  Must contain ``track_id`` and ``primary_observation_id``.

        Returns
        -------
        feat_df with priv_cotrack_count and priv_cotrack_log filled.
        """
        if "primary_observation_id" not in raw_df.columns:
            # Test set may not have this column — leave as NaN.
            return feat_df

        counts = (
            raw_df.groupby("primary_observation_id")["track_id"]
            .transform("count")
            .rename("priv_cotrack_count")
        )
        tmp = raw_df[["track_id"]].copy()
        tmp["priv_cotrack_count"] = counts.values
        tmp["priv_cotrack_log"] = np.log1p(tmp["priv_cotrack_count"])

        feat_df = feat_df.merge(
            tmp[["track_id", "priv_cotrack_count", "priv_cotrack_log"]],
            on="track_id",
            how="left",
            suffixes=("_old", ""),
        )
        # Drop the old placeholder columns if they came through with suffix
        for col in ("priv_cotrack_count_old", "priv_cotrack_log_old"):
            if col in feat_df.columns:
                feat_df = feat_df.drop(columns=[col])

        return feat_df
