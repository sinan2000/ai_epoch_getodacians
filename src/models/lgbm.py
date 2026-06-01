"""
lgbm.py — LightGBM multiclass classifier for bird radar tracks.

Metric: Macro-averaged Mean Average Precision (macro mAP).
        mAP is a *ranking* metric — it rewards well-calibrated scores that
        consistently rank true positives above true negatives for every class.
        Threshold optimisation is irrelevant; probability calibration is critical.

Design decisions
----------------
1.  CV strategy: StratifiedGroupKFold (multiple seeds) — primary tuning CV.
    Groups = primary_observation_id so flock members never leak across folds.

2.  Adversarial validation set: the 15 % of training rows most resembling
    the test distribution (by P(test|x)) are held out as an independent
    final evaluation set.  This is a better proxy for test performance than
    a random held-out split.

3.  Sample weights from adversarial predictions: P(test|x) / (1 - P(test|x))
    upweights train samples that look like test, mitigating covariate shift.

4.  Class-aware strategies:
    • is_unbalance=True in LightGBM automatically scales class weights by
      frequency — necessary because Cormorants are ~1.5 % of training data.
    • Class-specific PR-AUC (macro-AP) is monitored per fold.

5.  Calibration: Isotonic regression is fitted on OOF predictions per class
    to correct systematic score distortion from the boosted tree ensemble.

6.  Diagnostics: feature importances (gain + split), SHAP values,
    per-class confusion matrix, OOF metrics table.

Usage
-----
    # Normal training (no LODO)
    python -m src.models.lgbm

    # Training + LODO diagnostic
    python -m src.models.lgbm --lodo

    # Override paths / hyperparameters
    python -m src.models.lgbm \\
        --train features/v3/train_features.csv \\
        --test  features/v3/test_features.csv  \\
        --out   models/v3/                     \\
        --n-splits 5 --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    confusion_matrix,
    make_scorer,
    average_precision_score
)
from sklearn.preprocessing import LabelEncoder

try:
    import shap

    _SHAP_OK = True
except ImportError:
    _SHAP_OK = False
    warnings.warn("shap not installed — SHAP analysis will be skipped.", stacklevel=1)

from src.utils import (
    TARGET_COL,
    TRACK_ID_COL,
    GROUP_COL,
    TRAIN_DROP_COLS,
    SEED,
    ADV_VAL_FRAC,
    latest_version_file,
    make_sgkf_splits,
    make_lodo_splits,
    next_version_dir,
    describe_splits,
    latest_version_dir,
    PipelineLogger,
)

# LightGBM base hyperparameters — tuned for macro mAP on this dataset.
# Key choices:
#   • num_leaves=63: balanced between depth and generalisation
#   • min_child_samples=10: prevents overfitting on rare Cormorant class
#   • class_weight="balanced": correct imbalance handling for multiclass.
#     is_unbalance is hardcoded binary-only in LightGBM's C++ backend and
#     is silently ignored for multiclass — class_weight is the sklearn-API
#     equivalent that actually works.
#   • num_class set dynamically from label encoder
_LGBM_BASE_PARAMS: Dict = dict(
    objective="multiclass",
    metric="multi_logloss",  # used for early stopping; mAP evaluated externally
    num_leaves=63,
    max_depth=-1,
    learning_rate=0.05,
    n_estimators=1000,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    min_child_samples=10,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=SEED,
    class_weight="balanced",  # MUST use class_weight for multiclass; is_unbalance is binary-only!
    n_jobs=-1,
    verbose=-1,
)

_EARLY_STOPPING_ROUNDS = 50


# ── Metric helpers ───────────────────────────────────────────────────


def macro_map(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: List[str],
    le: LabelEncoder,
) -> Tuple[float, Dict[str, float]]:
    """
    Compute macro-averaged mAP and per-class AP.

    Parameters
    ----------
    y_true  : integer-encoded true labels
    y_prob  : (n_samples, n_classes) probability matrix
    classes : ordered class name list (matches columns of y_prob)
    le      : LabelEncoder used to encode y_true

    Returns
    -------
    (macro_map, {class_name: ap_score})
    """
    per_class: Dict[str, float] = {}
    for i, cls in enumerate(classes):
        binary = (y_true == le.transform([cls])[0]).astype(int)
        per_class[cls] = average_precision_score(binary, y_prob[:, i])
    return float(np.mean(list(per_class.values()))), per_class


def _weighted_map(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weights: np.ndarray,
    classes: List[str],
    le: LabelEncoder,
) -> float:
    """
    Weighted macro mAP — AP computed with sample weights, then macro-averaged.
    Used to evaluate OOF performance with adversarial importance weighting.
    """
    aps = []
    for i, cls in enumerate(classes):
        binary = (y_true == le.transform([cls])[0]).astype(int)
        aps.append(
            average_precision_score(binary, y_prob[:, i], sample_weight=sample_weights)
        )
    return float(np.mean(aps))


# ── Isotonic calibration ─────────────────────────────────────────────


class MulticlassIsotonicCalibrator:
    """
    Fits one isotonic regressor per class on OOF scores, then applies them
    at inference time so probability outputs are well-calibrated.

    Calibration is critical for mAP because the metric rewards ranking:
    a monotone transformation of scores by class is the minimal correction
    needed to improve precision at every recall level.
    """

    def __init__(self, n_classes: int):
        self.regs: List[IsotonicRegression] = [
            IsotonicRegression(out_of_bounds="clip") for _ in range(n_classes)
        ]
        self._fitted = False

    def fit(self, y_true_int: np.ndarray, y_prob: np.ndarray) -> None:
        for i, reg in enumerate(self.regs):
            binary = (y_true_int == i).astype(float)
            reg.fit(y_prob[:, i], binary)
        self._fitted = True

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        assert self._fitted, "Call fit() first."
        calibrated = np.column_stack(
            [self.regs[i].predict(y_prob[:, i]) for i in range(len(self.regs))]
        )
        # Re-normalise rows to sum to 1 (isotonic breaks the simplex constraint)
        row_sums = calibrated.sum(axis=1, keepdims=True)
        return calibrated / np.where(row_sums > 0, row_sums, 1.0)


# ── Feature helpers ──────────────────────────────────────────────────


def _feature_cols(df: pd.DataFrame) -> List[str]:
    """Return model-ready feature columns."""
    exclude = TRAIN_DROP_COLS | {TARGET_COL}
    return [c for c in df.columns if c not in exclude]


def _load_adv_results(
    adv_path: Optional[str],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load adversarial validation indices and sample weights from a JSON file
    produced by adversarial_validation.py, if provided.

    Returns (adv_val_indices, sample_weights) or (None, None).
    """
    if adv_path is None or not Path(adv_path).exists():
        raise FileNotFoundError(
            f"Adversarial validation results not found at '{adv_path}'.\n"
            f"Run `python -m src.analysis.adversarial_validation` first.\n"
            f"The adversarial val set and sample weights are required for "
            f"a correct training pipeline — skipping them silently would "
            f"produce unreliable results."
        )
    with open(adv_path) as f:
        d = json.load(f)
    adv_val_idx = (
        np.array(d["adv_val_indices"], dtype=int) if "adv_val_indices" in d else None
    )
    sw = np.array(d["sample_weights"], dtype=float) if "sample_weights" in d else None
    return adv_val_idx, sw


# ── Training pipeline ────────────────────────────────────────────────


def train(
    train_path: str,
    test_path: str,
    *,
    out_dir: str = latest_version_dir("models/lgbm_v1"),
    n_splits: int = 5,
    seeds: List[int] = (SEED, SEED + 1, SEED + 2),
    lgbm_params: Optional[Dict] = None,
    run_lodo: bool = False,
) -> None:
    """
    Full training pipeline.

    Parameters
    ----------
    train_path        : path to train_features.csv
    test_path         : path to test_features.csv
    out_dir           : directory where all artefacts are saved
    n_splits          : CV folds per seed
    seeds             : list of random seeds for StratifiedGroupKFold
    lgbm_params       : optional override dict merged onto _LGBM_BASE_PARAMS
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    params = {**_LGBM_BASE_PARAMS, **(lgbm_params or {})}

    # ── 1. Load data ─────────────────────────────────────────────────
    print(f"\n[train_lgbm] Loading {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"  → {len(train_df)} rows, {len(train_df.columns)} cols")

    print(f"[train_lgbm] Loading {test_path}")
    test_df = pd.read_csv(test_path)
    print(f"  → {len(test_df)} rows")

    feat_cols = _feature_cols(train_df)
    # Only use features present in both splits (prevents transform crash)
    feat_cols = [c for c in feat_cols if c in test_df.columns]
    print(f"  → {len(feat_cols)} shared feature columns")

    X = train_df[feat_cols].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    X_test = (
        test_df[feat_cols].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    )

    # ── 2. Encode labels ─────────────────────────────────────────────
    le = LabelEncoder()
    y = le.fit_transform(train_df[TARGET_COL].values)
    n_classes = len(le.classes_)
    params["num_class"] = n_classes
    ordered_classes = list(le.classes_)  # deterministic class order
    print(f"  → Classes: {ordered_classes}")
    print(f"  → Distribution:\n{train_df[TARGET_COL].value_counts().to_string()}")

    # ── 3. Adversarial validation set and sample weights ─────────────
    adv_val_indices, sample_weights_full = _load_adv_results(
        latest_version_file("features", "adv_results.json")
    )

    if adv_val_indices is None:
        # Derive inline from a pre-run adversarial validation if the JSON
        # isn't available yet — fall back to the highest-priv_flock rows
        # (a rough proxy) or a simple date-stratified split.
        print(
            "  [WARN] No adversarial results JSON found. "
            "Run adversarial_validation.py first for best results.\n"
            "  Falling back to last-15%-by-index as adv_val set."
        )
        n_adv = max(1, int(ADV_VAL_FRAC * len(train_df)))
        adv_val_indices = np.arange(len(train_df) - n_adv, len(train_df))
        sample_weights_full = np.ones(len(train_df))

    # Normalise weights so the mean == 1 (preserves effective sample size)
    sample_weights_full = sample_weights_full / sample_weights_full.mean()

    # ── Class × Date reweighting ──────────────────────────────────
    # If Pigeons are 87% from Oct 25, the model learns "Oct 25 conditions
    # = Pigeon" rather than "Pigeon flight signature = Pigeon".
    # Reweight by 1/f_{c,d} so every (class, date) combination contributes
    # equally — forces the model to learn species-intrinsic features.
    if "meta_timestamp_start" in train_df.columns and TARGET_COL in train_df.columns:
        _dates = pd.to_datetime(train_df["meta_timestamp_start"], utc=True).dt.date
        _class_date = train_df[TARGET_COL].astype(str) + "_" + _dates.astype(str)
        _cd_counts = _class_date.map(_class_date.value_counts())
        _cd_weights = 1.0 / np.sqrt(_cd_counts.clip(lower=1))
        # Normalize so mean = 1, then multiply with existing adversarial weights
        _cd_weights = _cd_weights / _cd_weights.mean()
        sample_weights_full = sample_weights_full * _cd_weights.values
        # Re-normalize combined weights
        sample_weights_full = sample_weights_full / sample_weights_full.mean()
        print(
            f"  → Applied class×date reweighting  "
            f"weight range: [{sample_weights_full.min():.3f}, {sample_weights_full.max():.3f}]"
        )

    """
    # ── Density ratio weighting (KLIEP/uLSIF) ────────────────────────
    # Estimates p_test(x) / p_train(x) directly and uses it as sample
    # weight.  This corrects covariate shift more precisely than the
    # adversarial P(test|x)/(1-P(test|x)) approach because it estimates
    # the density ratio without the intermediate classification step.
    # Combined multiplicatively with existing weights (adversarial +
    # class×date) for compound correction.
    try:
        from densratio import densratio

        # Use shared feature columns only, replace inf with NaN
        X_dr_train = X.replace([np.inf, -np.inf], np.nan).fillna(0).values
        X_dr_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0).values

        print("\n  [density_ratio] Fitting uLSIF density ratio estimator...")
        dr = densratio(X_dr_train, X_dr_test, verbose=False)
        dr_weights = dr.compute_density_ratio(X_dr_train)

        # Clip aggressively — with AUC 0.79 the ratios can be extreme.
        # Cap at 20× median to avoid high-variance instability.
        dr_median = np.median(dr_weights)
        dr_cap = 20.0 * max(dr_median, 1e-4)
        dr_weights = np.clip(dr_weights, 1e-2, dr_cap)
        dr_weights = dr_weights / dr_weights.mean()

        # Multiply with existing weights
        sample_weights_full = sample_weights_full * dr_weights
        sample_weights_full = sample_weights_full / sample_weights_full.mean()

        print(
            f"  [density_ratio] Applied density ratio weights  "
            f"raw range: [{dr_weights.min():.3f}, {dr_weights.max():.3f}]  "
            f"combined range: [{sample_weights_full.min():.3f}, {sample_weights_full.max():.3f}]"
        )
    except ImportError:
        print(
            "  [density_ratio] densratio not installed — skipping. pip install densratio"
        )
    except Exception as e:
        print(
            f"  [density_ratio] Failed: {e} — continuing without density ratio weights"
        )
    """
    
    # Boolean mask: True = adversarial val row (held out from ALL CV folds)
    adv_val_mask = np.zeros(len(train_df), dtype=bool)
    adv_val_mask[adv_val_indices] = True

    X_adv = X[adv_val_mask]
    y_adv = y[adv_val_mask]
    sw_adv = sample_weights_full[adv_val_mask]

    # CV is run only on the non-adv rows
    X_cv = X[~adv_val_mask]
    y_cv = y[~adv_val_mask]
    sw_cv = sample_weights_full[~adv_val_mask]
    train_cv_df = train_df[~adv_val_mask].reset_index(drop=True)

    print(
        f"  → Adversarial val set : {adv_val_mask.sum()} rows  "
        f"CV set : {(~adv_val_mask).sum()} rows"
    )

    # ── 4. Generate CV splits ─────────────────────────────────────────
    # GROUP_COL must exist in train_cv_df for SGKF; if not present (e.g.
    # the feature CSV dropped it), fall back to KFold.
    if GROUP_COL in train_cv_df.columns:
        splits = make_sgkf_splits(
            train_cv_df,
            n_splits=n_splits,
            seeds=list(seeds),
            check_balance=True,
        )
        print(
            f"\n  CV strategy: StratifiedGroupKFold  "
            f"({n_splits} folds × {len(seeds)} seeds = {len(splits)} folds)"
        )
        print(describe_splits(train_cv_df, splits, "SGKF").to_string())
    else:
        from sklearn.model_selection import StratifiedKFold

        warnings.warn(
            f"[train_lgbm] GROUP_COL '{GROUP_COL}' not found — "
            "falling back to StratifiedKFold (no group protection).",
            stacklevel=1,
        )
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        splits = list(skf.split(X_cv, y_cv))

    # ── 5. OOF loop ───────────────────────────────────────────────────
    oof_proba = np.zeros((len(X_cv), n_classes))
    fold_maps: List[float] = []
    all_importances: List[pd.Series] = []
    best_iterations: List[int] = []

    print("\n── OOF training ────────────────────────────────────────────")
    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va = X_cv.iloc[tr_idx], X_cv.iloc[va_idx]
        y_tr, y_va = y_cv[tr_idx], y_cv[va_idx]
        sw_tr = sw_cv[tr_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr,
            y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[
                lgb.early_stopping(_EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=200),
            ],
        )

        proba_va = model.predict_proba(X_va)
        oof_proba[va_idx] = proba_va

        fold_map, per_cls = macro_map(y_va, proba_va, ordered_classes, le)
        fold_maps.append(fold_map)
        best_iterations.append(model.best_iteration_)

        imp = pd.Series(
            model.feature_importances_,
            index=feat_cols,
            name=f"fold_{fold}",
        )
        all_importances.append(imp)

        cls_str = "  ".join(f"{c[:4]}={v:.3f}" for c, v in per_cls.items())
        print(
            f"  fold {fold:02d}  mAP={fold_map:.4f}  "
            f"best_iter={model.best_iteration_}  [{cls_str}]"
        )

    # ── 6. OOF metrics ────────────────────────────────────────────────
    oof_map, oof_per_cls = macro_map(y_cv, oof_proba, ordered_classes, le)
    oof_map_weighted = _weighted_map(y_cv, oof_proba, sw_cv, ordered_classes, le)

    print(f"\n── OOF Results ─────────────────────────────────────────────")
    print(f"  Macro mAP (unweighted) : {oof_map:.4f}")
    print(f"  Macro mAP (adv-weighted): {oof_map_weighted:.4f}")
    print(
        f"  Mean fold mAP          : {np.mean(fold_maps):.4f} ± {np.std(fold_maps):.4f}"
    )
    print(
        f"  Best iterations        : {best_iterations}  (mean={np.mean(best_iterations):.0f})"
    )
    print(f"\n  Per-class AP (OOF):")
    for cls, ap in sorted(oof_per_cls.items(), key=lambda x: -x[1]):
        print(f"    {cls:<25s}  {ap:.4f}")

    # OOF confusion matrix (argmax of probabilities)
    y_pred_oof = np.argmax(oof_proba, axis=1)
    cm = confusion_matrix(y_cv, y_pred_oof, labels=list(range(n_classes)))
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in ordered_classes],
        columns=[f"pred_{c}" for c in ordered_classes],
    )
    print(f"\n  OOF Confusion Matrix (argmax predictions):\n{cm_df.to_string()}")
    cm_df.to_csv(out / "oof_confusion_matrix.csv")

    # Save OOF probabilities for ensemble blending
    oof_df = pd.DataFrame(oof_proba, columns=ordered_classes)
    oof_df["y_true"] = y_cv
    oof_df.to_csv(out / "oof_proba.csv", index=False)
    print(f"  OOF probabilities saved → {out / 'oof_proba.csv'}")

    # ── 7. Isotonic calibration on OOF scores ─────────────────────────
    print("\n── Calibration ─────────────────────────────────────────────")
    calibrator = MulticlassIsotonicCalibrator(n_classes)
    calibrator.fit(y_cv, oof_proba)
    oof_proba_cal = calibrator.transform(oof_proba)

    cal_map, cal_per_cls = macro_map(y_cv, oof_proba_cal, ordered_classes, le)
    print(f"  Post-calibration OOF mAP : {cal_map:.4f}  (Δ={cal_map - oof_map:+.4f})")
    for cls, ap in sorted(cal_per_cls.items(), key=lambda x: -x[1]):
        delta = ap - oof_per_cls[cls]
        print(f"    {cls:<25s}  {ap:.4f}  (Δ={delta:+.4f})")

    # ── 8. Adversarial validation set evaluation ──────────────────────
    print("\n── Adversarial Validation Set ──────────────────────────────")
    # We need OOF-equivalent predictions for the adv set — train a final
    # model on all CV data and predict on the adv set.
    best_n = int(np.mean(best_iterations))
    params_final = {**params, "n_estimators": best_n}
    final_model = lgb.LGBMClassifier(**params_final)
    final_model.fit(X_cv, y_cv, sample_weight=sw_cv)

    adv_proba = final_model.predict_proba(X_adv)
    adv_proba_cal = calibrator.transform(adv_proba)

    adv_map, adv_per_cls = macro_map(y_adv, adv_proba_cal, ordered_classes, le)
    adv_map_weighted = _weighted_map(y_adv, adv_proba_cal, sw_adv, ordered_classes, le)
    print(f"  Adversarial val mAP (calibrated)          : {adv_map:.4f}")
    print(f"  Adversarial val mAP (calibrated, weighted): {adv_map_weighted:.4f}")
    print(f"  Per-class AP (adversarial val, calibrated):")
    for cls, ap in sorted(adv_per_cls.items(), key=lambda x: -x[1]):
        print(f"    {cls:<25s}  {ap:.4f}")

    adv_cm = confusion_matrix(
        y_adv, np.argmax(adv_proba_cal, axis=1), labels=list(range(n_classes))
    )
    adv_cm_df = pd.DataFrame(
        adv_cm,
        index=[f"true_{c}" for c in ordered_classes],
        columns=[f"pred_{c}" for c in ordered_classes],
    )
    print(f"\n  Adversarial Val Confusion Matrix:\n{adv_cm_df.to_string()}")
    adv_cm_df.to_csv(out / "adv_val_confusion_matrix.csv")

    # ── 9. Final model on all training data ───────────────────────────
    print("\n── Final model (all train data) ────────────────────────────")
    final_model_full = lgb.LGBMClassifier(**params_final)
    final_model_full.fit(X, y, sample_weight=sample_weights_full)
    print(f"  Trained final model with n_estimators={best_n}")

    # ── 10. Feature importance ────────────────────────────────────────
    print("\n── Feature Importance ──────────────────────────────────────")
    imp_gain = pd.concat(all_importances, axis=1).mean(axis=1)
    imp_gain = (imp_gain / imp_gain.sum()).sort_values(ascending=False)

    imp_split = pd.Series(
        final_model_full.booster_.feature_importance(importance_type="split"),
        index=feat_cols,
    )
    imp_split = (imp_split / imp_split.sum()).sort_values(ascending=False)

    imp_df = pd.DataFrame(
        {
            "gain": imp_gain,
            "split": imp_split,
            "rank_gain": imp_gain.rank(ascending=False).astype(int),
            "rank_split": imp_split.rank(ascending=False).astype(int),
        }
    ).sort_values("gain", ascending=False)

    print(f"  Top-20 features (by gain):")
    print(imp_df.head(20).to_string())
    imp_df.to_csv(out / "feature_importance.csv")

    # ── 11. SHAP analysis ─────────────────────────────────────────────
    if _SHAP_OK:
        print("\n── SHAP Analysis ───────────────────────────────────────────")
        _compute_shap(final_model_full, X, feat_cols, ordered_classes, out)
    else:
        print("\n  [SHAP skipped — install shap for SHAP analysis]")

    # ── 11.5. MLLS label-shift correction (Alexandari et al., 2020) ───
    # Estimates the true test label distribution via EM, using the
    # calibrated confusion matrix from OOF predictions.  Adjusts test
    # probabilities so they reflect the (likely different) test prior
    # instead of the training prior.
    #
    # Why here: MLLS requires calibrated probabilities (isotonic already
    # applied) and the OOF confusion structure.  The correction is a
    # simple reweighting of the class axis — no retraining needed.
    print("\n── MLLS Label-Shift Correction ─────────────────────────────")

    # Generate calibrated test predictions first — MLLS needs them.

    test_proba = final_model_full.predict_proba(X_test)
    test_proba_cal = calibrator.transform(test_proba)

    def _mlls_correction(
        oof_proba_cal: np.ndarray,
        y_train_int: np.ndarray,
        test_proba_cal: np.ndarray,
        n_classes: int,
        max_iter: int = 200,
        tol: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Maximum Likelihood Label Shift (MLLS) via EM.

        Returns (corrected_test_proba, estimated_test_class_weights).

        The EM loop estimates w_k = p_test(y=k) / p_train(y=k) for each
        class k, then reweights test posteriors accordingly.
        """
        # Training prior: empirical class frequencies
        train_prior = np.bincount(y_train_int, minlength=n_classes).astype(float)
        train_prior /= train_prior.sum()

        # Initialise weights uniformly (no shift assumed)
        # Floor at a small positive value to prevent any class from
        # collapsing to zero — even if the classifier assigns near-zero
        # probability to a class on test, we should not erase it entirely.
        w = np.ones(n_classes)
        _MLLS_WEIGHT_FLOOR = 0.01  # no class can drop below 1% of its train prior

        for iteration in range(max_iter):
            # E-step: reweight test posteriors by current w
            adjusted = test_proba_cal * w[np.newaxis, :]
            row_sums = adjusted.sum(axis=1, keepdims=True)
            adjusted /= np.where(row_sums > 0, row_sums, 1.0)

            # M-step: new weight = mean adjusted posterior / train prior
            # This is the ratio of estimated test marginal to train marginal.
            # Floor weights to prevent class erasure — Pigeons may have
            # low test probability but should not be driven to exactly zero.
            test_marginal = adjusted.mean(axis=0)
            w_new = test_marginal / np.clip(train_prior, 1e-8, None)
            w_new = np.clip(w_new, _MLLS_WEIGHT_FLOOR, None)

            # Convergence check
            if np.max(np.abs(w_new - w)) < tol:
                print(f"  MLLS converged at iteration {iteration + 1}")
                w = w_new
                break
            w = w_new
        else:
            print(
                f"  MLLS did not converge in {max_iter} iterations (continuing anyway)"
            )

        # Final reweighting
        corrected = test_proba_cal * w[np.newaxis, :]
        row_sums = corrected.sum(axis=1, keepdims=True)
        corrected /= np.where(row_sums > 0, row_sums, 1.0)

        return corrected, w

    test_proba_mlls, mlls_weights = _mlls_correction(
        oof_proba_cal, y_cv, test_proba_cal, n_classes
    )

    # Report the estimated shift
    train_prior = np.bincount(y_cv, minlength=n_classes).astype(float)
    train_prior /= train_prior.sum()
    est_test_prior = train_prior * mlls_weights
    est_test_prior /= est_test_prior.sum()

    print(f"  Estimated label shift (train prior → test prior):")
    print(f"  {'Class':<25s}  {'train':>7s}  {'est_test':>8s}  {'weight':>7s}")
    print(f"  {'─'*25}  {'─'*7}  {'─'*8}  {'─'*7}")
    for i, cls in enumerate(ordered_classes):
        print(
            f"  {cls:<25s}  {train_prior[i]:7.4f}  "
            f"{est_test_prior[i]:8.4f}  {mlls_weights[i]:7.3f}"
        )

    # Use MLLS-corrected probabilities for submission
    # (keep uncorrected as fallback if shift estimate looks degenerate)
    weight_spread = mlls_weights.max() / max(mlls_weights.min(), 1e-8)
    if weight_spread > 100:
        print(
            f"  ⚠ MLLS weight spread is {weight_spread:.1f}x — suspiciously large. "
            f"Falling back to uncorrected calibrated probabilities."
        )
        # test_proba_cal stays as-is for section 12
    else:
        print(f"  ✓ MLLS weight spread {weight_spread:.1f}x — applying correction.")
        test_proba_cal = test_proba_mlls  # overwrites for section 12

    # ── 12. Test set predictions ──────────────────────────────────────
    print("\n── Test Predictions ────────────────────────────────────────")
    # test_proba_cal already computed (and possibly MLLS-corrected) above

    submission = pd.DataFrame(test_proba_cal, columns=ordered_classes)
    if TRACK_ID_COL in test_df.columns:
        submission.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
    submission.to_csv(out / "submission.csv", index=False)
    print(f"  Submission saved → {out / 'submission.csv'}  shape={submission.shape}")

    # ── 13. Save summary metrics ──────────────────────────────────────
    summary = {
        "oof_macro_map": oof_map,
        "oof_macro_map_weighted": float(oof_map_weighted),
        "oof_macro_map_calibrated": cal_map,
        "adv_val_macro_map_calibrated": adv_map,
        "adv_val_macro_map_calibrated_weighted": float(adv_map_weighted),
        "fold_maps": fold_maps,
        "fold_maps_mean": float(np.mean(fold_maps)),
        "fold_maps_std": float(np.std(fold_maps)),
        "best_iterations": best_iterations,
        "best_n_estimators": best_n,
        "n_features": len(feat_cols),
        "n_classes": n_classes,
        "classes": ordered_classes,
        "oof_per_class_ap": oof_per_cls,
        "adv_val_per_class_ap": adv_per_cls,
        "calibrated_per_class_ap": cal_per_cls,
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Metrics → {out / 'metrics.json'}")
    print(f"  All artefacts saved to {out}/")

    # ── 14. LODO diagnostic (optional) ────────────────────────────────
    if run_lodo and "meta_timestamp_start" in train_df.columns:
        print("\n── LODO Diagnostic ─────────────────────────────────────────")
        print("  Purpose: identify features/classes that collapse on unseen dates.")
        print("  This simulates the test scenario more aggressively than SGKF.\n")

        # LODO operates on ALL training data (no adv holdout) for maximum
        # signal — we want to see which dates cause problems.
        lodo_df = train_df.copy()
        lodo_df["date"] = pd.to_datetime(
            lodo_df["meta_timestamp_start"], utc=True
        ).dt.date

        lodo_splits = make_lodo_splits(lodo_df, check_balance=False)
        dates = sorted(lodo_df["date"].unique())

        print(f"  {len(lodo_splits)} folds (one per date): {dates}")
        print(describe_splits(lodo_df, lodo_splits, "LODO").to_string())

        X_full = (
            train_df[feat_cols]
            .replace([np.inf, -np.inf], np.nan)
            .reset_index(drop=True)
        )
        y_full = le.transform(train_df[TARGET_COL].values)
        sw_full = sample_weights_full

        lodo_fold_maps = []
        lodo_per_cls_all = {cls: [] for cls in ordered_classes}

        # Use fewer estimators for speed — this is diagnostic, not final
        params_lodo = {**params, "n_estimators": 500}

        lodo_importances = []
        lodo_perm_importances = []

        for fold, (tr_idx, va_idx) in enumerate(lodo_splits):
            X_tr, X_va = X_full.iloc[tr_idx], X_full.iloc[va_idx]
            y_tr, y_va = y_full[tr_idx], y_full[va_idx]
            sw_tr = sw_full[tr_idx]

            model_lodo = lgb.LGBMClassifier(**params_lodo)
            model_lodo.fit(
                X_tr,
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[
                    lgb.early_stopping(_EARLY_STOPPING_ROUNDS, verbose=False),
                    lgb.log_evaluation(period=999),  # suppress
                ],
            )
            lodo_importances.append(
                pd.Series(
                    model_lodo.feature_importances_,
                    index=feat_cols,
                    name=f"lodo_{fold}",
                )
            )

            # ── Permutation importance on held-out date ───────────
            # Measures actual predictive contribution by shuffling
            # each feature and measuring mAP drop on the unseen date.
            # Unlike gain importance, this captures whether a feature
            # ACTUALLY helps on out-of-distribution dates.

            perm_result = permutation_importance(
                model_lodo,
                X_va,
                y_va,
                scoring=_macro_map_scorer,  # sklearn uses OVR macro by default
                n_repeats=5,
                random_state=SEED,
                n_jobs=-1,
            )
            lodo_perm_importances.append(
                pd.Series(
                    perm_result.importances_mean,
                    index=feat_cols,
                    name=f"lodo_perm_{fold}",
                )
            )

            proba_va = model_lodo.predict_proba(X_va)

            # Per-class AP — some classes may have 0 samples in a date fold
            per_cls = {}
            for i, cls in enumerate(ordered_classes):
                binary = (y_va == le.transform([cls])[0]).astype(int)
                if binary.sum() == 0:
                    per_cls[cls] = float("nan")
                else:
                    per_cls[cls] = average_precision_score(binary, proba_va[:, i])

            valid_aps = [v for v in per_cls.values() if not np.isnan(v)]
            fold_map = float(np.mean(valid_aps)) if valid_aps else float("nan")
            lodo_fold_maps.append(fold_map)

            for cls in ordered_classes:
                lodo_per_cls_all[cls].append(per_cls[cls])

            date_str = str(dates[fold])
            n_val = len(va_idx)
            cls_str = "  ".join(
                f"{c[:4]}={'-.---' if np.isnan(v) else f'{v:.3f}'}"
                for c, v in per_cls.items()
            )
            print(
                f"  LODO fold {fold} [{date_str}]  n={n_val:>4d}  mAP={fold_map:.4f}  [{cls_str}]"
            )

        # ── LODO per-feature importance ───────────────────────────────
        # Average feature importance across LODO folds to see which features
        # the model relies on when forced to generalize across dates.
        if lodo_importances:
            lodo_imp = pd.concat(lodo_importances, axis=1).mean(axis=1)
            lodo_imp = (lodo_imp / lodo_imp.sum()).sort_values(ascending=False)

            # Compare with SGKF importance
            sgkf_imp = pd.concat(all_importances, axis=1).mean(axis=1)
            sgkf_imp = sgkf_imp / sgkf_imp.sum()

            imp_compare = pd.DataFrame(
                {
                    "sgkf_gain": sgkf_imp,
                    "lodo_gain": lodo_imp,
                }
            ).fillna(0)
            imp_compare["ratio"] = imp_compare["lodo_gain"] / imp_compare[
                "sgkf_gain"
            ].clip(lower=1e-8)
            imp_compare = imp_compare.sort_values("ratio", ascending=True)

            print(
                f"\n  Features that LOSE importance under LODO (temporal exploiters):"
            )
            losers = imp_compare[imp_compare["ratio"] < 0.7].head(10)
            for feat, row in losers.iterrows():
                print(
                    f"    {feat:<35s}  SGKF={row['sgkf_gain']:.4f}  LODO={row['lodo_gain']:.4f}  ratio={row['ratio']:.2f}"
                )

            print(
                f"\n  Features that GAIN importance under LODO (robust generalizers):"
            )
            winners = (
                imp_compare[imp_compare["ratio"] > 1.3]
                .sort_values("ratio", ascending=False)
                .head(10)
            )
            for feat, row in winners.iterrows():
                print(
                    f"    {feat:<35s}  SGKF={row['sgkf_gain']:.4f}  LODO={row['lodo_gain']:.4f}  ratio={row['ratio']:.2f}"
                )

            imp_compare.sort_values("ratio").to_csv(out / "lodo_feature_comparison.csv")

            # ── Permutation importance analysis ──────────────────────
            # This is the primary feature selection criterion.
            # Features that are consistently important across ALL dates
            # (low variance) are genuinely class-predictive.
            # Features important in SGKF but not here are temporal artifacts.
            if lodo_perm_importances:
                perm_df = pd.concat(lodo_perm_importances, axis=1)

                perm_mean = perm_df.mean(axis=1)  # mean importance across dates
                perm_std = perm_df.std(axis=1)  # variance across dates
                perm_min = perm_df.min(axis=1)  # worst-date importance

                perm_summary = pd.DataFrame(
                    {
                        "perm_mean": perm_mean,
                        "perm_std": perm_std,
                        "perm_min": perm_min,
                        # Stability ratio: mean / std — high = consistent across dates
                        "perm_stability": (perm_mean / perm_std.clip(lower=1e-8)),
                        # Compare to SGKF gain importance
                        "sgkf_gain": sgkf_imp,
                    }
                ).sort_values("perm_mean", ascending=False)

                # Flag features that SGKF thinks are important but LODO
                # permutation says are not — these are temporal artifacts.
                sgkf_top = set(sgkf_imp.nlargest(20).index)
                perm_top = set(perm_mean.nlargest(20).index)
                spurious = sgkf_top - perm_top

                print(f"\n  ── LODO Permutation Importance ───────────────────────")
                print(f"  Top-15 features by mean permutation importance:")
                print(
                    f"  {'Feature':<40s}  {'perm_mean':>9s}  {'perm_std':>9s}  {'perm_min':>9s}  {'stability':>9s}"
                )
                print(f"  {'─'*40}  {'─'*9}  {'─'*9}  {'─'*9}  {'─'*9}")
                for feat, row in perm_summary.head(15).iterrows():
                    print(
                        f"  {feat:<40s}  {row['perm_mean']:9.4f}  "
                        f"{row['perm_std']:9.4f}  {row['perm_min']:9.4f}  "
                        f"{row['perm_stability']:9.1f}"
                    )

                if spurious:
                    print(
                        f"\n  ⚠ Features in SGKF top-20 but NOT in LODO permutation top-20:"
                    )
                    print(
                        f"    These are likely exploiting temporal patterns, not species signal."
                    )
                    for f in sorted(spurious):
                        sgkf_rank = int(sgkf_imp.rank(ascending=False).get(f, 0))
                        perm_rank = int(perm_mean.rank(ascending=False).get(f, 0))
                        print(
                            f"    • {f:<40s}  SGKF rank={sgkf_rank:>3d}  LODO perm rank={perm_rank:>3d}"
                        )

                # Features with negative permutation importance hurt the
                # model on unseen dates — strong removal candidates.
                harmful = perm_summary[perm_summary["perm_mean"] < 0]
                if len(harmful) > 0:
                    print(
                        f"\n  ✗ Features with NEGATIVE mean permutation importance (harmful on unseen dates):"
                    )
                    for feat, row in harmful.iterrows():
                        print(f"    • {feat:<40s}  perm_mean={row['perm_mean']:.4f}")

                perm_summary.to_csv(out / "lodo_permutation_importance.csv")
                print(
                    f"\n  LODO permutation importance saved → {out / 'lodo_permutation_importance.csv'}"
                )

        # ── LODO summary ──────────────────────────────────────────────
        valid_maps = [m for m in lodo_fold_maps if not np.isnan(m)]
        lodo_mean = float(np.mean(valid_maps)) if valid_maps else float("nan")
        lodo_std = float(np.std(valid_maps)) if valid_maps else float("nan")

        print(f"\n  LODO mean mAP: {lodo_mean:.4f} ± {lodo_std:.4f}")
        print(f"  SGKF mean mAP: {np.mean(fold_maps):.4f} ± {np.std(fold_maps):.4f}")
        gap = np.mean(fold_maps) - lodo_mean
        print(f"  Gap (SGKF - LODO): {gap:+.4f}")
        if gap > 0.05:
            print(f"  ⚠ Large gap suggests features are exploiting temporal patterns.")
        elif gap > 0.02:
            print(f"  ⚡ Moderate gap — some temporal leakage likely.")
        else:
            print(f"  ✓ Small gap — features appear temporally robust.")

        # Per-class comparison
        print(f"\n  Per-class AP comparison (SGKF OOF vs LODO mean):")
        print(f"  {'Class':<25s}  {'SGKF':>8s}  {'LODO':>8s}  {'Gap':>8s}")
        print(f"  {'─'*25}  {'─'*8}  {'─'*8}  {'─'*8}")
        for cls in ordered_classes:
            sgkf_ap = oof_per_cls.get(cls, float("nan"))
            lodo_vals = [v for v in lodo_per_cls_all[cls] if not np.isnan(v)]
            lodo_ap = float(np.mean(lodo_vals)) if lodo_vals else float("nan")
            cls_gap = (
                sgkf_ap - lodo_ap
                if not (np.isnan(sgkf_ap) or np.isnan(lodo_ap))
                else float("nan")
            )
            print(
                f"  {cls:<25s}  {sgkf_ap:8.4f}  " f"{'nan':>8s}"
                if np.isnan(lodo_ap)
                else f"  {cls:<25s}  {sgkf_ap:8.4f}  {lodo_ap:8.4f}  {cls_gap:+8.4f}"
            )

        # Save LODO results
        lodo_summary = {
            "lodo_mean_map": lodo_mean,
            "lodo_std_map": lodo_std,
            "lodo_fold_maps": lodo_fold_maps,
            "sgkf_lodo_gap": gap,
            "lodo_per_class_ap": {
                cls: float(np.nanmean(lodo_per_cls_all[cls])) for cls in ordered_classes
            },
        }
        # Append permutation-based feature selection lists if available
        if lodo_perm_importances:
            perm_df = pd.concat(lodo_perm_importances, axis=1)
            perm_mean = perm_df.mean(axis=1)
            # Robust features: positive mean perm importance AND positive on worst date
            perm_min = perm_df.min(axis=1)
            robust_features = perm_mean[
                (perm_mean > 0) & (perm_min > -0.01)
            ].index.tolist()
            lodo_summary["robust_features"] = sorted(robust_features)
            lodo_summary["n_robust_features"] = len(robust_features)
            # Harmful features: negative mean perm importance
            harmful_features = perm_mean[perm_mean < 0].index.tolist()
            lodo_summary["harmful_features"] = sorted(harmful_features)
        with open(out / "lodo_diagnostic.json", "w") as f:
            json.dump(lodo_summary, f, indent=2)
        print(f"\n  LODO results → {out / 'lodo_diagnostic.json'}")

    elif run_lodo:
        print("\n  [LODO skipped — meta_timestamp_start not in features]")

    return summary


# ── SHAP helper ──────────────────────────────────────────────────────


def _compute_shap(
    model: lgb.LGBMClassifier,
    X: pd.DataFrame,
    feat_cols: List[str],
    classes: List[str],
    out: Path,
    max_rows: int = 500,
) -> None:
    """
    Compute SHAP values for the final model and save mean |SHAP| per feature.

    Uses TreeExplainer (exact, fast for LightGBM).  For multiclass, SHAP
    returns a list of (n_samples, n_features) arrays — one per class.
    We compute mean |SHAP| across all classes and samples as a single
    global importance measure, and also save per-class mean |SHAP|.

    SHAP API behaviour varies by version:
      - shap < 0.40 : shap_values() returns List[ndarray(n, f)] — one per class
      - shap >= 0.40: shap_values() returns ndarray(n, f, n_classes) or
                      an Explanation object whose .values is (n, f, n_classes)

    We normalise both shapes into a consistent list-of-2D-arrays form so the
    rest of the function is version-agnostic.

    Only the first *max_rows* rows are used to keep memory bounded.
    """
    n_classes = len(classes)
    n_feats = len(feat_cols)

    X_sample = X.iloc[:max_rows] if hasattr(X, "iloc") else X[:max_rows]
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X_sample)

    # ── Normalise to List[ndarray(n_rows, n_features)] ────────────────
    if isinstance(raw, list):
        # Old API: list of (n, f) arrays — one per class.
        shap_list = [np.abs(sv) for sv in raw]
    else:
        # New API: single array.  Possible shapes:
        #   (n, f, n_classes)  — standard multiclass
        #   (n, f)             — binary or already reduced
        arr = raw.values if hasattr(raw, "values") else raw  # unwrap Explanation
        if arr.ndim == 3 and arr.shape[2] == n_classes:
            # (n, f, n_classes) → split along last axis
            shap_list = [np.abs(arr[:, :, i]) for i in range(n_classes)]
        elif arr.ndim == 2 and arr.shape[1] == n_feats:
            # Already (n, f) — duplicate across classes as best effort
            shap_list = [np.abs(arr)] * n_classes
        else:
            raise ValueError(
                f"Unexpected SHAP array shape {arr.shape}. "
                f"Expected (n, {n_feats}, {n_classes}) or (n, {n_feats})."
            )

    # ── Global mean |SHAP| ────────────────────────────────────────────
    mean_abs_shap = np.mean([sv.mean(axis=0) for sv in shap_list], axis=0)  # (n_feats,)
    shap_global = pd.Series(mean_abs_shap, index=feat_cols).sort_values(ascending=False)

    # Per-class mean |SHAP|
    per_class_shap = pd.DataFrame(
        {cls: shap_list[i].mean(axis=0) for i, cls in enumerate(classes)},
        index=feat_cols,
    )
    per_class_shap["mean_all_classes"] = mean_abs_shap
    per_class_shap = per_class_shap.sort_values("mean_all_classes", ascending=False)

    shap_global.to_csv(out / "shap_global.csv", header=["mean_abs_shap"])
    per_class_shap.to_csv(out / "shap_per_class.csv")

    print(f"  SHAP top-20 features (global mean |SHAP|):")
    print(shap_global.head(20).to_string())
    print(f"  SHAP saved → {out / 'shap_per_class.csv'}")


# ── CLI ──────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train LightGBM classifier for bird radar tracks."
    )
    parser.add_argument(
        "--train",
        default=None,
        help="Path to train_features.csv (default: latest version auto-detected)",
    )
    parser.add_argument(
        "--test",
        default=None,
        help="Path to test_features.csv",
    )
    parser.add_argument(
        "--out",
        default=next_version_dir("models/lgbm_v1"),
        help="Output directory for all artefacts (default: models/lgbm_v1)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="CV folds per seed (default: 5)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[SEED, SEED + 1, SEED + 2],
        help="Random seeds for SGKF (default: 42 43 44)",
    )
    parser.add_argument(
        "--lodo",
        action="store_true",
        default=False,
        help="Run LODO diagnostic after main training (default: False)",
    )

    args = parser.parse_args()

    # Auto-detect latest feature files if not specified
    train_path = args.train or str(
        latest_version_file("features", "train_features.csv")
    )
    test_path = args.test or str(latest_version_file("features", "test_features.csv"))

    with PipelineLogger(args.out) as log:
        log.section("LightGBM Training")
        train(
            train_path=train_path,
            test_path=test_path,
            out_dir=args.out,
            n_splits=args.n_splits,
            seeds=args.seeds,
            run_lodo=args.lodo,
        )

def _macro_map_scorer(estimator, X, y):
    """
    Custom scorer for permutation_importance that computes macro mAP
    using predict_proba. Works with multiclass LightGBM.
    """
    proba = estimator.predict_proba(X)
    n_classes = proba.shape[1]
    aps = []
    for i in range(n_classes):
        binary = (y == i).astype(int)
        if binary.sum() == 0:
            continue  # skip classes not present in this fold
        aps.append(average_precision_score(binary, proba[:, i]))
    return float(np.mean(aps)) if aps else 0.0
 

if __name__ == "__main__":
    main()
