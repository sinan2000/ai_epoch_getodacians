import warnings
import numpy as np
import pandas as pd
from typing import Optional
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Features used to impute flock size — all must be radar-available at test time.
# These are *column names* as they appear in the merged feature DataFrame,
# i.e. after build_feature_dataframe has run all feature sets.

FLOCK_REGRESSOR_FEATURES = [
    # RCS — body/flock size signal
    "rcs_db_median",  # robust central tendency
    "rcs_db_p95",  # upper tail (flock RCS spikes)
    "rcs_db_min",  # floor (single-bird minimum)
    "rcs_lin_cv",  # RCS variability
    "rcs_spectral_entropy",  # modulation pattern
    "rcs_db_range",  # dynamic range
    # Speed — flock behavior
    "kin_gs_median",  # robust speed
    "kin_gs_std",  # speed variability (low for flocks)
    "kin_airspeed_raw",  # wind-independent speed
    # Trajectory — formation flight
    "kin_sinuosity",  # straightness (flocks = straight)
    "kin_katz_fd",  # trajectory complexity
    "kin_net_disp_m",  # displacement
    "kin_turn_rate_mean",  # turning behavior
    "kin_heading_circ_std",  # heading dispersion
    # Altitude
    "kin_alt_mean",  # flight level
    "kin_alt_range",  # altitude variability
    # Track metadata
    "kin_duration_s",  # track length (NEW)
    "kin_n_points",  # sampling density (NEW)
    # Privileged radar classification
    "priv_radar_size_ordinal",  # radar's own size estimate
    "priv_is_flock",  # radar's flock flag
]


# ── Flock size regressor ─────────────────────────────────────────────


class FlockSizeRegressor:
    """
    Two-stage flock size imputation.

    Stage 1 — fit (train only):
        Trains a GradientBoostingRegressor on log1p(n_birds_observed)
        using out-of-fold predictions to prevent leakage.

    Stage 2 — transform (train + test):
        Applies the fitted model to fill ``priv_flock_size_pred`` and
        ``priv_flock_size_pred_exp`` in any feature DataFrame.

    Parameters
    ----------
    n_splits : int
        Number of OOF folds.  Default 5.
    seed : int
        Random seed for reproducibility.
    gbr_kwargs : dict
        Extra keyword arguments forwarded to GradientBoostingRegressor.

    Usage
    -----
    From build_features.py (after the main feature loop):

        from src.features.privileged import FlockSizeRegressor

        fsr = FlockSizeRegressor()
        train_feats = fsr.fit_transform(train_feats, train_raw_df)
        test_feats  = fsr.transform(test_feats)
    """

    def __init__(
        self,
        n_splits: int = 5,
        seed: int = 42,
        **gbr_kwargs,
    ):
        self.n_splits = n_splits
        self.seed = seed
        self._gbr_kwargs = {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "min_samples_leaf": 5,
            "random_state": seed,
            **gbr_kwargs,
        }
        self._model: Optional[Pipeline] = None
        self._is_fitted = False

    # ── Public API ────────────────────────────────────────────────────

    def fit_transform(
        self,
        train_feats: pd.DataFrame,
        train_raw: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Fit on training data and fill OOF flock size predictions.

        Parameters
        ----------
        train_feats : feature DataFrame (output of build_feature_dataframe).
        train_raw   : original train CSV (must have n_birds_observed, track_id).

        Returns
        -------
        train_feats with priv_flock_size_pred and priv_flock_size_pred_exp filled.
        """
        from sklearn.model_selection import KFold

        # ── Resolve target ────────────────────────────────────────────
        y_raw = self._get_n_birds(train_feats, train_raw)
        mask_valid = ~np.isnan(y_raw)  # rows with observed n_birds

        if mask_valid.sum() < 20:
            warnings.warn(
                "[FlockSizeRegressor] Too few labelled rows to fit flock regressor "
                f"({mask_valid.sum()} valid). Predictions left as NaN.",
                stacklevel=2,
            )
            return train_feats

        y_log = np.where(mask_valid, np.log1p(y_raw), np.nan)

        # ── Build input matrix ────────────────────────────────────────
        X = self._get_X(train_feats)

        # ── OOF loop ─────────────────────────────────────────────────
        oof_preds = np.full(len(train_feats), np.nan)
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

        # Only fold over rows that have an observed target
        valid_indices = np.where(mask_valid)[0]
        X_valid = X[valid_indices]
        y_valid = y_log[valid_indices]

        for fold, (tr_idx, va_idx) in enumerate(kf.split(X_valid)):
            pipe = self._build_pipeline()
            pipe.fit(X_valid[tr_idx], y_valid[tr_idx])
            oof_preds[valid_indices[va_idx]] = pipe.predict(X_valid[va_idx])

        # ── Fit final model on all valid rows ─────────────────────────
        self._model = self._build_pipeline()
        self._model.fit(X_valid, y_valid)
        self._is_fitted = True

        # ── Write predictions back ────────────────────────────────────
        train_feats = train_feats.copy()
        train_feats["priv_flock_size_pred"] = oof_preds
        train_feats["priv_flock_size_pred_exp"] = np.where(
            ~np.isnan(oof_preds), np.expm1(oof_preds), np.nan
        )

        oof_valid = ~np.isnan(oof_preds)
        print(
            f"[FlockSizeRegressor] OOF R² = "
            f"{self._r2(y_log[oof_valid], oof_preds[oof_valid]):.4f} "
            f"({oof_valid.sum()} rows)"
        )

        return train_feats

    def transform(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted model to a feature DataFrame (test set).

        Parameters
        ----------
        feat_df : feature DataFrame (output of build_feature_dataframe).

        Returns
        -------
        feat_df with priv_flock_size_pred and priv_flock_size_pred_exp filled.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "FlockSizeRegressor must be fitted before calling transform(). "
                "Call fit_transform(train_feats, train_raw) first."
            )

        X = self._get_X(feat_df)
        preds = self._model.predict(X)

        feat_df = feat_df.copy()
        feat_df["priv_flock_size_pred"] = preds
        feat_df["priv_flock_size_pred_exp"] = np.expm1(preds)

        return feat_df

    # ── Private helpers ───────────────────────────────────────────────

    def _build_pipeline(self) -> Pipeline:
        """Imputer → GBR pipeline (handles NaN input features)."""
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("gbr", GradientBoostingRegressor(**self._gbr_kwargs)),
            ]
        )

    def _get_X(self, feat_df: pd.DataFrame) -> np.ndarray:
        """Extract and align regressor input features, guaranteeing shape."""
        missing = [c for c in FLOCK_REGRESSOR_FEATURES if c not in feat_df.columns]
        if missing:
            warnings.warn(
                f"[FlockSizeRegressor] Missing input features (filled with NaN): "
                f"{missing}",
                stacklevel=3,
            )

        # Build a perfectly aligned temporary DataFrame
        X_aligned = pd.DataFrame(index=feat_df.index)
        for col in FLOCK_REGRESSOR_FEATURES:
            X_aligned[col] = feat_df[col] if col in feat_df.columns else np.nan

        return X_aligned.values.astype(float)

    @staticmethod
    def _get_n_birds(
        feat_df: pd.DataFrame,
        raw_df: pd.DataFrame,
    ) -> np.ndarray:
        """
        Resolve n_birds_observed for each row in feat_df.

        Preference order:
          1. priv_n_birds_raw column in feat_df (already extracted by PrivilegedFeatures)
          2. n_birds_observed in raw_df, merged on track_id
        """
        if "priv_n_birds_raw" in feat_df.columns:
            return feat_df["priv_n_birds_raw"].values.astype(float)

        if "n_birds_observed" in raw_df.columns and "track_id" in raw_df.columns:
            merged = feat_df[["track_id"]].merge(
                raw_df[["track_id", "n_birds_observed"]],
                on="track_id",
                how="left",
            )
            return merged["n_birds_observed"].values.astype(float)

        return np.full(len(feat_df), np.nan)

    @staticmethod
    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
