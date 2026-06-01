"""
adversarial_validation.py — Detect and mitigate train/test distribution shift.

Pipeline
--------
1. Load the latest versioned train and test feature files.
2. Train a binary XGBoost classifier (train=0, test=1) to measure how
   easily the two sets can be told apart.
3. Report ROC-AUC and per-feature adversarial importances.
4. Produce three artefacts for downstream use:
     a. A list of high-leakage feature names to drop.
     b. An adversarial validation split (train rows most resembling test).
     c. Per-sample importance weights  w = P(test|x) / (1 - P(test|x))
        clipped to [0.1, 10.0] for use as XGBoost sample_weight.

Usage
-----
    # As a script
    python -m src.analysis.adversarial_validation

    # As a library
    from src.adversarial_validation import run_adversarial_validation
    result = run_adversarial_validation()
    clean_features   = result.safe_features
    adv_val_idx      = result.adv_val_indices
    sample_weights   = result.sample_weights
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from scipy.stats import ks_2samp
from collections import defaultdict

from src.utils import (
    PipelineLogger,
    latest_version_file,
    latest_version_dir,
    SEED,
    TRAIN_DROP_COLS,
    ADV_VAL_FRAC,
    TARGET_COL,
    make_lodo_splits,
)

from scipy.stats import chisquare
from lightgbm import LGBMClassifier
from sklearn.preprocessing import LabelEncoder


# ── Configuration ────────────────────────────────────────────────────

FEATURES_BASE_DIR = "features"

# XGBoost binary classifier — deliberately shallow to avoid overfitting
# to noise; we want to detect *systematic* shift, not memorise outliers.
_ADV_XGB_PARAMS = dict(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="auc",
    random_state=SEED,
    n_jobs=-1,
    verbosity=0,
)

# AUC thresholds from the competition brief.
_AUC_THRESHOLDS = {
    0.50: "No detectable shift — features generalise freely.",
    0.60: "Moderate shift — investigate top adversarial features.",
    0.70: "Significant shift — remove or transform problematic features.",
    0.80: "Severe shift / possible leakage — critical intervention needed.",
}

# Importance weight clip range (Zając 2016).
_WEIGHT_LO = 0.1
_WEIGHT_HI = 10.0

# A feature is flagged as leaky if its mean adversarial importance across
# is highly disproportionate (e.g., >= 3x the uniform baseline).
_LEAKAGE_MULTIPLIER = 3.0

# ── Result container ─────────────────────────────────────────────────


@dataclass
class AdversarialValidationResult:
    """
    All outputs produced by run_adversarial_validation().

    Attributes
    ----------
    auc : float
        Mean ROC-AUC of the adversarial classifier (5-fold CV).
    auc_std : float
        Standard deviation of per-fold AUC scores.
    importances : pd.Series
        Mean adversarial feature importance (gain), sorted descending.
    leaky_features : List[str]
        Features exceeding _LEAKAGE_IMPORTANCE_THRESHOLD.  Drop these
        before training the bird classifier.
    safe_features : List[str]
        All feature columns *not* in leaky_features.
    adv_val_indices : np.ndarray
        Row indices (into the original train DataFrame) of the
        adversarial validation set — the ADV_VAL_FRAC fraction of
        training samples most resembling test data.
    sample_weights : np.ndarray
        Per-sample importance weights for every training row:
            w = P(test|x) / (1 - P(test|x)), clipped to [0.1, 10.0].
        Pass as `sample_weight` to XGBoost / LightGBM during bird
        classification training to upweight train samples that resemble
        test data.
    p_test : np.ndarray
        Raw P(test|x) probability for every training row (unclipped).
    """

    auc: float
    auc_std: float
    importances: pd.Series
    leaky_features: List[str]
    safe_features: List[str]
    adv_val_indices: np.ndarray
    sample_weights: np.ndarray
    p_test: np.ndarray


# ── Core logic ───────────────────────────────────────────────────────


def _interpret_auc(auc: float) -> str:
    """Return the human-readable severity string for a given AUC."""
    for threshold in sorted(_AUC_THRESHOLDS.keys(), reverse=True):
        if auc >= threshold:
            return _AUC_THRESHOLDS[threshold]
    return _AUC_THRESHOLDS[0.50]


def _feature_cols(df: pd.DataFrame) -> List[str]:
    """Return model-ready feature columns (drop meta / target / id cols)."""
    COLS = TRAIN_DROP_COLS + ["kin_frac_above_200m_resid", "kin_gs_mean_resid", "kin_gs_p95_resid", "kin_frac_above_200m"]
    return [c for c in df.columns if c not in TRAIN_DROP_COLS]


def run_adversarial_validation(
    features_dir: str | Path = FEATURES_BASE_DIR,
    *,
    n_cv_folds: int = 5,
    adv_val_frac: float = ADV_VAL_FRAC,
    verbose: bool = True,
) -> AdversarialValidationResult:
    """
    Full adversarial validation pipeline.

    Parameters
    ----------
    features_dir : str | Path
        Base directory scanned for the latest versioned feature files.
        Expects sub-directories like v1/, v2/, … each containing
        train_features.csv and test_features.csv.
    n_cv_folds : int
        Number of stratified CV folds for AUC estimation.  Default 5.
    adv_val_frac : float
        Fraction of training rows to include in the adversarial validation
        set (those with highest P(test)).  Default 0.15.
    verbose : bool
        Print progress and summary to stdout.

    Returns
    -------
    AdversarialValidationResult
    """
    # ── 1. Load features ─────────────────────────────────────────────
    train_path = latest_version_file(features_dir, "train_features.csv")
    test_path = latest_version_file(features_dir, "test_features.csv")

    if verbose:
        print(f"[adv_val] Train features : {train_path}")
        print(f"[adv_val] Test features  : {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    feat_cols = _feature_cols(train_df)
    # Align columns — test may lack TARGET_COL; both must share feat_cols.
    shared_feats = [c for c in feat_cols if c in test_df.columns]
    if len(shared_feats) < len(feat_cols):
        missing = set(feat_cols) - set(shared_feats)
        warnings.warn(
            f"[adv_val] {len(missing)} feature(s) present in train but not "
            f"test — excluded from adversarial classifier: {sorted(missing)}",
            stacklevel=2,
        )
        feat_cols = shared_feats

    if verbose:
        print(f"[adv_val] Adversarial feature count : {len(feat_cols)}")
        print(f"[adv_val] Train rows : {len(train_df)}  " f"Test rows : {len(test_df)}")

    # ── 2. Build combined dataset with binary label ───────────────────
    # label 0 = train, label 1 = test
    X_train_adv = train_df[feat_cols].copy()
    X_test_adv = test_df[feat_cols].copy()

    X_combined = pd.concat([X_train_adv, X_test_adv], ignore_index=True)
    y_combined = np.array([0] * len(train_df) + [1] * len(test_df), dtype=int)

    # Replace infinities that sometimes arise from safe_div with NaN so
    # XGBoost's internal NaN handling takes over gracefully.
    X_combined.replace([np.inf, -np.inf], np.nan, inplace=True)

    # ── 3. Cross-validated adversarial AUC ───────────────────────────
    skf = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=SEED)

    fold_aucs: List[float] = []
    fold_importances: List[pd.Series] = []
    oof_proba = np.full(len(X_combined), np.nan)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_combined, y_combined)):
        X_tr = X_combined.iloc[tr_idx]
        y_tr = y_combined[tr_idx]
        X_va = X_combined.iloc[va_idx]
        y_va = y_combined[va_idx]

        clf = XGBClassifier(**_ADV_XGB_PARAMS)
        clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )

        proba_va = clf.predict_proba(X_va)[:, 1]
        oof_proba[va_idx] = proba_va
        auc = roc_auc_score(y_va, proba_va)
        fold_aucs.append(auc)

        imp = pd.Series(
            clf.feature_importances_,
            index=feat_cols,
            name=f"fold_{fold}",
        )
        fold_importances.append(imp)

        if verbose:
            print(f"  fold {fold}  AUC = {auc:.4f}")

    mean_auc = float(np.mean(fold_aucs))
    std_auc = float(np.std(fold_aucs))

    # Mean importance across folds, normalised to sum to 1.
    mean_imp = pd.concat(fold_importances, axis=1).mean(axis=1)
    total_imp = mean_imp.sum()
    if total_imp > 0:
        mean_imp = (mean_imp / total_imp).sort_values(ascending=False)
    else:
        # XGBoost found no useful splits across any fold — features
        # generalise perfectly, AUC should be ~0.50.
        if verbose:
            print(
                "[adv_val] WARNING: all feature importances are zero — "
                "no splits found.  AUC should be near 0.50."
            )
        mean_imp = mean_imp.sort_values(ascending=False)

    # ── 4. Identify leaky features ────────────────────────────────────
    # Baseline importance if all features contributed equally.
    uniform_baseline = 1.0 / len(feat_cols) if feat_cols else 0.0
    dynamic_threshold = uniform_baseline * _LEAKAGE_MULTIPLIER

    leaky = mean_imp[mean_imp >= dynamic_threshold].index.tolist()
    safe = [c for c in feat_cols if c not in leaky]

    # ── 5. Adversarial validation set ────────────────────────────────
    # Take the training rows (label=0) with highest P(test).
    # These are the training samples most likely to be drawn from the
    # same distribution as test — a better held-out proxy than random CV.
    train_proba = oof_proba[: len(train_df)]  # OOF probas for train rows only
    n_adv_val = max(1, int(adv_val_frac * len(train_df)))
    adv_val_indices = np.argsort(train_proba)[::-1][:n_adv_val]

    # ── 6. Sample importance weights ─────────────────────────────────
    # w = P(test|x) / (1 - P(test|x))  — Zając (2016)
    # Upweights training samples that look like test; downweights easy
    # train-only samples.  Clipped to avoid extreme values.
    eps = 1e-6
    p_test = np.clip(train_proba, eps, 1 - eps)
    raw_weights = p_test / (1.0 - p_test)
    sample_weights = np.clip(raw_weights, _WEIGHT_LO, _WEIGHT_HI)

    # ── 7. Summary report ────────────────────────────────────────────
    if verbose:
        print(f"\n[adv_val] ── Summary ─────────────────────────────────")
        print(f"  Mean AUC : {mean_auc:.4f} ± {std_auc:.4f}")
        print(f"  Interpretation : {_interpret_auc(mean_auc)}")
        print(f"\n  Top-10 adversarial features (by gain):")
        for feat, imp in mean_imp.head(10).items():
            flag = "  ← LEAKY" if feat in leaky else ""
            print(f"    {feat:<45s}  {imp:.4f}{flag}")
        print(f"\n  Leaky features ({len(leaky)}) flagged for removal:")
        for f in leaky:
            print(f"    • {f}")
        print(
            f"\n  Adversarial val set : {len(adv_val_indices)} rows "
            f"({adv_val_frac:.0%} of train) with highest P(test)"
        )
        print(
            f"  Sample weight range : "
            f"[{sample_weights.min():.3f}, {sample_weights.max():.3f}]  "
            f"mean={sample_weights.mean():.3f}"
        )

    # ── 8. Per-feature KS tests (each train-date vs pooled test) ─────
    # Identifies features that shift seasonally — high KS across multiple
    # dates means the feature is confounded with calendar time, not just
    # one anomalous day.
    if "meta_timestamp_start" in train_df.columns and verbose:
        print(f"\n[adv_val] ── Per-feature KS diagnostic ───────────────────")
        train_dates = pd.to_datetime(train_df["meta_timestamp_start"], utc=True).dt.date

        ks_results = defaultdict(list)  # feat -> list of (date, ks_stat, p_val)

        for date, grp in train_df.groupby(train_dates):
            if len(grp) < 20:  # skip tiny date slices
                continue
            for feat in feat_cols:
                train_vals = grp[feat].dropna().values
                test_vals = test_df[feat].dropna().values
                if len(train_vals) < 10 or len(test_vals) < 10:
                    continue
                stat, pval = ks_2samp(train_vals, test_vals)
                ks_results[feat].append((date, stat, pval))

        # A feature is "consistently shifted" if its median KS stat across
        # dates is high — not just spiking on one date.
        feat_median_ks = {
            feat: np.median([r[1] for r in records])
            for feat, records in ks_results.items()
        }
        feat_median_ks = pd.Series(feat_median_ks).sort_values(ascending=False)

        # Cross-reference: features that are BOTH high-KS AND high adversarial
        # importance are the most dangerous — spurious and exploitable.
        print(f"\n  Top-15 features by median KS statistic (across dates):")
        print(f"  {'Feature':<45s}  {'med_KS':>7s}  {'adv_imp':>8s}  {'verdict'}")
        print(f"  {'─'*45}  {'─'*7}  {'─'*8}  {'─'*20}")
        for feat, med_ks in feat_median_ks.head(15).items():
            adv_imp = mean_imp.get(feat, 0.0)
            # "doubly dangerous" = high KS AND high adversarial importance
            if med_ks > 0.15 and adv_imp > uniform_baseline:
                verdict = "⚠ DOUBLY DANGEROUS"
            elif med_ks > 0.15:
                verdict = "shifted but unused"
            else:
                verdict = ""
            print(f"  {feat:<45s}  {med_ks:7.3f}  {adv_imp:8.4f}  {verdict}")

    # ── 9. BBSD diagnostic (Lipton et al., 2018) ─────────────────────
    # Compare predicted label distributions per training date.
    # If they swing wildly but within-class feature distributions are
    # stable, label shift dominates over covariate shift.
    #
    # Requires a trained classifier — we use a quick LightGBM on the
    # train data with LOO-date predictions.  Alternatively, accept
    # pre-computed OOF predictions via an optional parameter.
    if "meta_timestamp_start" in train_df.columns and verbose:
        print(f"\n[adv_val] ── BBSD label-shift diagnostic ─────────────────")

        # 1. Prepare data and dates
        train_df["date_only"] = pd.to_datetime(
            train_df["meta_timestamp_start"], utc=True
        ).dt.date
        unique_dates = sorted(train_df["date_only"].unique())

        le = LabelEncoder()
        y_encoded = le.fit_transform(train_df[TARGET_COL].values)
        n_cls = len(le.classes_)
        X_bbsd = train_df[feat_cols].replace([np.inf, -np.inf], np.nan)

        date_pred_dist = {}
        date_true_dist = {}

        # 2. Use your exact LODO splits to prevent leakage
        lodo_splits = make_lodo_splits(
            train_df, date_col="date_only", check_balance=False
        )

        # 3. Fast LODO LightGBM training
        for tr_idx, va_idx in lodo_splits:
            date = train_df["date_only"].iloc[va_idx[0]]

            clf = LGBMClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(X_bbsd.iloc[tr_idx], y_encoded[tr_idx])

            preds = clf.predict(X_bbsd.iloc[va_idx])

            pred_counts = np.bincount(preds, minlength=n_cls).astype(float)
            pred_counts /= pred_counts.sum()
            date_pred_dist[date] = pred_counts

            true_counts = np.bincount(y_encoded[va_idx], minlength=n_cls).astype(float)
            true_counts /= true_counts.sum()
            date_true_dist[date] = true_counts

        # Compare predicted distributions across dates using chi-squared
        pooled_pred = np.mean(list(date_pred_dist.values()), axis=0)

        print(f"\n  Per-date predicted vs pooled distribution (chi² test):")
        print(f"  {'Date':<12s}  {'chi²':>8s}  {'p-val':>8s}  {'pred_dist'}")
        print(f"  {'─'*12}  {'─'*8}  {'─'*8}  {'─'*40}")

        high_chi_dates = []
        for date in unique_dates:
            if date not in date_pred_dist:
                continue
            observed = date_pred_dist[date] * 1000  # scale for chi²
            expected = np.clip(pooled_pred * 1000, 0.01, None)
            chi2, pval = chisquare(observed, expected)
            dist_str = "  ".join(
                f"{c[:4]}={v:.2f}" for c, v in zip(le.classes_, date_pred_dist[date])
            )
            flag = " ← SHIFTED" if pval < 0.05 else ""
            print(f"  {str(date):<12s}  {chi2:8.1f}  {pval:8.4f}  [{dist_str}]{flag}")
            if pval < 0.05:
                high_chi_dates.append(date)

        frac_shifted = len(high_chi_dates) / max(len(unique_dates), 1)
        if frac_shifted > 0.5:
            print(f"\n  → {frac_shifted:.0%} dates shifted: LABEL SHIFT is dominant.")
        else:
            print(
                f"\n  → {frac_shifted:.0%} dates shifted: COVARIATE SHIFT is dominant."
            )

    train_df.drop(columns=["date_only"], inplace=True)

    return AdversarialValidationResult(
        auc=mean_auc,
        auc_std=std_auc,
        importances=mean_imp,
        leaky_features=leaky,
        safe_features=safe,
        adv_val_indices=adv_val_indices,
        sample_weights=sample_weights,
        p_test=p_test,
    )


# ── CLI ──────────────────────────────────────────────────────────────


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Adversarial validation — detect train/test distribution shift."
    )
    parser.add_argument(
        "--features-dir",
        default=FEATURES_BASE_DIR,
        help="Base directory containing versioned feature folders (default: features/)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of CV folds for AUC estimation (default: 5)",
    )
    parser.add_argument(
        "--adv-val-frac",
        type=float,
        default=ADV_VAL_FRAC,
        help=f"Fraction of train rows used as adversarial val set "
        f"(default: {ADV_VAL_FRAC})",
    )

    args = parser.parse_args()

    log_dir_path = Path(latest_version_dir(args.features_dir))

    with PipelineLogger(log_dir_path, "adversarial.log") as log:
        log.section("Adversarial Validation")
        result = run_adversarial_validation(
            features_dir=args.features_dir,
            n_cv_folds=args.folds,
            adv_val_frac=args.adv_val_frac,
            verbose=True,
        )

        # Save weights and indices to JSON so train_lgbm.py can load them
        import json

        out_json = log_dir_path / "adv_results.json"
        with open(out_json, "w") as f:
            json.dump(
                {
                    "adv_val_indices": result.adv_val_indices.tolist(),
                    "sample_weights": result.sample_weights.tolist(),
                },
                f,
            )
        print(f"  [adv_val] Saved adversarial results → {out_json}")


if __name__ == "__main__":
    main()
