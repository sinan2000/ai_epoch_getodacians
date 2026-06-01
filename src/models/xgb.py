"""
xgb.py — XGBoost multiclass classifier for bird radar tracks.

Mirrors lgbm.py exactly in structure:
    • Same CV splits (StratifiedGroupKFold, same seeds)
    • Same adversarial val holdout + sample weights
    • Same isotonic calibration on OOF scores
    • Same SHAP / importance / confusion matrix diagnostics

Key differences from LightGBM:
    • XGBoost's exact or hist tree method explores different split points
      than LightGBM's histogram binning, giving genuine ensemble diversity.
    • scale_pos_weight is binary-only in XGBoost; for multiclass we pass
      per-sample weights computed from class frequencies instead.
    • XGBoost handles NaN natively (learned default direction at each split).

Usage:
    python -m src.models.xgb
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

try:
    import shap

    _SHAP_OK = True
except ImportError:
    _SHAP_OK = False

from src.utils import (
    TARGET_COL,
    TRACK_ID_COL,
    GROUP_COL,
    TRAIN_DROP_COLS,
    SEED,
    ADV_VAL_FRAC,
    latest_version_file,
    make_sgkf_splits,
    describe_splits,
    PipelineLogger,
    next_version_dir,
)

# ── XGBoost hyperparameters ──────────────────────────────────────────
# Deliberately different from LightGBM to maximise ensemble diversity:
#   • tree_method="hist" for speed, but XGBoost's histogram implementation
#     differs from LightGBM's (different binning, different split strategy)
#   • max_depth=7 (vs LightGBM num_leaves=63 ≈ depth 6) — slightly deeper
#   • Higher regularisation (reg_alpha=0.3, reg_lambda=3.0) to compensate
#   • Lower learning rate (0.03) with more estimators for smoother convergence
_XGB_BASE_PARAMS: Dict = dict(
    objective="multi:softprob",
    eval_metric="mlogloss",
    tree_method="hist",
    max_depth=7,
    learning_rate=0.03,
    n_estimators=1500,
    subsample=0.8,
    colsample_bytree=0.7,
    min_child_weight=5,
    reg_alpha=0.3,
    reg_lambda=3.0,
    random_state=SEED,
    n_jobs=-1,
    verbosity=0,
)

_EARLY_STOPPING_ROUNDS = 50


# ── Metric helpers (identical to lgbm.py) ────────────────────────────


def macro_map(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: List[str],
    le: LabelEncoder,
) -> Tuple[float, Dict[str, float]]:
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
    aps = []
    for i, cls in enumerate(classes):
        binary = (y_true == le.transform([cls])[0]).astype(int)
        aps.append(
            average_precision_score(binary, y_prob[:, i], sample_weight=sample_weights)
        )
    return float(np.mean(aps))


# ── Isotonic calibration (identical to lgbm.py) ─────────────────────


class MulticlassIsotonicCalibrator:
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
        assert self._fitted
        calibrated = np.column_stack(
            [self.regs[i].predict(y_prob[:, i]) for i in range(len(self.regs))]
        )
        row_sums = calibrated.sum(axis=1, keepdims=True)
        return calibrated / np.where(row_sums > 0, row_sums, 1.0)


# ── Feature / data helpers ───────────────────────────────────────────


def _feature_cols(df: pd.DataFrame) -> List[str]:
    exclude = TRAIN_DROP_COLS | {TARGET_COL}
    return [c for c in df.columns if c not in exclude]


def _load_adv_results(
    adv_path: Optional[str],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if adv_path is None or not Path(adv_path).exists():
        raise FileNotFoundError(
            f"Adversarial validation results not found at '{adv_path}'.\n"
            f"Run `python -m src.analysis.adversarial_validation` first."
        )
    with open(adv_path) as f:
        d = json.load(f)
    adv_val_idx = (
        np.array(d["adv_val_indices"], dtype=int) if "adv_val_indices" in d else None
    )
    sw = np.array(d["sample_weights"], dtype=float) if "sample_weights" in d else None
    return adv_val_idx, sw


def _compute_balanced_weights(y: np.ndarray) -> np.ndarray:
    """
    Compute per-sample weights that balance class frequencies.

    XGBoost's multi:softprob doesn't support class_weight='balanced'
    natively (that's an sklearn LGBMClassifier feature).  Instead we
    manually compute sample weights inversely proportional to class
    frequency, matching sklearn's 'balanced' formula:
        w_c = n_samples / (n_classes * n_c)
    """
    return compute_sample_weight("balanced", y)


# ── Training pipeline ────────────────────────────────────────────────


def train(
    train_path: str,
    test_path: str,
    *,
    out_dir: str = "models/xgb_v1",
    n_splits: int = 5,
    seeds: List[int] = (SEED, SEED + 1, SEED + 2),
    xgb_params: Optional[Dict] = None,
) -> Dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    params = {**_XGB_BASE_PARAMS, **(xgb_params or {})}

    # ── 1. Load data ─────────────────────────────────────────────────
    print(f"\n[train_xgb] Loading {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"  → {len(train_df)} rows, {len(train_df.columns)} cols")

    print(f"[train_xgb] Loading {test_path}")
    test_df = pd.read_csv(test_path)
    print(f"  → {len(test_df)} rows")

    feat_cols = _feature_cols(train_df)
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
    ordered_classes = list(le.classes_)
    print(f"  → Classes: {ordered_classes}")
    print(f"  → Distribution:\n{train_df[TARGET_COL].value_counts().to_string()}")

    # ── 3. Adversarial validation set and sample weights ─────────────
    adv_val_indices, sample_weights_full = _load_adv_results(
        latest_version_file("features", "adv_results.json")
    )

    if adv_val_indices is None:
        n_adv = max(1, int(ADV_VAL_FRAC * len(train_df)))
        adv_val_indices = np.arange(len(train_df) - n_adv, len(train_df))
        sample_weights_full = np.ones(len(train_df))

    sample_weights_full = sample_weights_full / sample_weights_full.mean()

    adv_val_mask = np.zeros(len(train_df), dtype=bool)
    adv_val_mask[adv_val_indices] = True

    X_adv = X[adv_val_mask]
    y_adv = y[adv_val_mask]
    sw_adv = sample_weights_full[adv_val_mask]

    X_cv = X[~adv_val_mask]
    y_cv = y[~adv_val_mask]
    sw_cv = sample_weights_full[~adv_val_mask]
    train_cv_df = train_df[~adv_val_mask].reset_index(drop=True)

    print(
        f"  → Adversarial val set : {adv_val_mask.sum()} rows  "
        f"CV set : {(~adv_val_mask).sum()} rows"
    )

    # ── 4. Generate CV splits (SAME seeds as LightGBM) ───────────────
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

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        splits = list(skf.split(X_cv, y_cv))

    # ── 5. OOF loop ───────────────────────────────────────────────────
    oof_proba = np.zeros((len(X_cv), n_classes))
    fold_maps: List[float] = []
    all_importances: List[pd.Series] = []
    best_iterations: List[int] = []

    # Pre-compute balanced class weights for the full CV set.
    # These are multiplied with adversarial weights to get the final
    # per-sample weight: class balance × distribution shift correction.
    balanced_weights_cv = _compute_balanced_weights(y_cv)

    print("\n── OOF training ────────────────────────────────────────────")
    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va = X_cv.iloc[tr_idx], X_cv.iloc[va_idx]
        y_tr, y_va = y_cv[tr_idx], y_cv[va_idx]

        # Combine adversarial shift weights with class balance weights
        sw_tr = sw_cv[tr_idx] * balanced_weights_cv[tr_idx]

        model = XGBClassifier(**params, early_stopping_rounds=_EARLY_STOPPING_ROUNDS)
        model.fit(
            X_tr,
            y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )

        proba_va = model.predict_proba(X_va)
        oof_proba[va_idx] = proba_va

        fold_map, per_cls = macro_map(y_va, proba_va, ordered_classes, le)
        fold_maps.append(fold_map)
        best_iter = (
            model.best_iteration
            if hasattr(model, "best_iteration")
            else params["n_estimators"]
        )
        best_iterations.append(best_iter)

        imp = pd.Series(
            model.feature_importances_,
            index=feat_cols,
            name=f"fold_{fold}",
        )
        all_importances.append(imp)

        cls_str = "  ".join(f"{c[:4]}={v:.3f}" for c, v in per_cls.items())
        print(
            f"  fold {fold:02d}  mAP={fold_map:.4f}  "
            f"best_iter={best_iter}  [{cls_str}]"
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
    print(f"  Best iterations        : mean={np.mean(best_iterations):.0f}")
    print(f"\n  Per-class AP (OOF):")
    for cls, ap in sorted(oof_per_cls.items(), key=lambda x: -x[1]):
        print(f"    {cls:<25s}  {ap:.4f}")

    y_pred_oof = np.argmax(oof_proba, axis=1)
    cm = confusion_matrix(y_cv, y_pred_oof, labels=list(range(n_classes)))
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in ordered_classes],
        columns=[f"pred_{c}" for c in ordered_classes],
    )
    print(f"\n  OOF Confusion Matrix:\n{cm_df.to_string()}")
    cm_df.to_csv(out / "oof_confusion_matrix.csv")

    oof_df = pd.DataFrame(oof_proba, columns=ordered_classes)
    oof_df["y_true"] = y_cv
    oof_df.to_csv(out / "oof_proba.csv", index=False)
    print(f"  OOF probabilities saved → {out / 'oof_proba.csv'}")

    # ── 7. Isotonic calibration ───────────────────────────────────────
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
    best_n = int(np.mean(best_iterations))
    params_final = {**params, "n_estimators": best_n}

    # Train on all CV data with combined weights
    balanced_weights_all_cv = _compute_balanced_weights(y_cv)
    sw_final_cv = sw_cv * balanced_weights_all_cv

    final_model = XGBClassifier(**params_final)
    final_model.fit(X_cv, y_cv, sample_weight=sw_final_cv)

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

    # ── 9. Final model on ALL training data ───────────────────────────
    print("\n── Final model (all train data) ────────────────────────────")
    balanced_weights_all = _compute_balanced_weights(y)
    sw_all = sample_weights_full * balanced_weights_all

    final_model_full = XGBClassifier(**params_final)
    final_model_full.fit(X, y, sample_weight=sw_all)
    print(f"  Trained final model with n_estimators={best_n}")

    # ── 10. Feature importance ────────────────────────────────────────
    print("\n── Feature Importance ──────────────────────────────────────")
    imp_gain = pd.concat(all_importances, axis=1).mean(axis=1)
    imp_gain = (imp_gain / imp_gain.sum()).sort_values(ascending=False)

    imp_df = pd.DataFrame(
        {
            "gain": imp_gain,
            "rank_gain": imp_gain.rank(ascending=False).astype(int),
        }
    ).sort_values("gain", ascending=False)

    print(f"  Top-20 features (by gain):")
    print(imp_df.head(20).to_string())
    imp_df.to_csv(out / "feature_importance.csv")

    # ── 11. SHAP analysis ─────────────────────────────────────────────
    if _SHAP_OK:
        print("\n── SHAP Analysis ───────────────────────────────────────────")
        _compute_shap(final_model_full, X, feat_cols, ordered_classes, out)

    # ── 12. Test set predictions ──────────────────────────────────────
    print("\n── Test Predictions ────────────────────────────────────────")
    test_proba = final_model_full.predict_proba(X_test)
    test_proba_cal = calibrator.transform(test_proba)

    submission = pd.DataFrame(test_proba_cal, columns=ordered_classes)
    if TRACK_ID_COL in test_df.columns:
        submission.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
    submission.to_csv(out / "submission.csv", index=False)
    print(f"  Submission saved → {out / 'submission.csv'}  shape={submission.shape}")

    # ── 13. Save summary metrics ──────────────────────────────────────
    summary = {
        "model": "xgboost",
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

    return summary


# ── SHAP helper ──────────────────────────────────────────────────────


def _compute_shap(
    model: XGBClassifier,
    X: pd.DataFrame,
    feat_cols: List[str],
    classes: List[str],
    out: Path,
    max_rows: int = 500,
) -> None:
    n_classes = len(classes)
    X_sample = X.iloc[:max_rows]
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X_sample)

    if isinstance(raw, list):
        shap_list = [np.abs(sv) for sv in raw]
    else:
        arr = raw.values if hasattr(raw, "values") else raw
        if arr.ndim == 3 and arr.shape[2] == n_classes:
            shap_list = [np.abs(arr[:, :, i]) for i in range(n_classes)]
        elif arr.ndim == 2:
            shap_list = [np.abs(arr)] * n_classes
        else:
            print(f"  [SHAP] Unexpected shape {arr.shape} — skipping.")
            return

    mean_abs_shap = np.mean([sv.mean(axis=0) for sv in shap_list], axis=0)
    shap_global = pd.Series(mean_abs_shap, index=feat_cols).sort_values(ascending=False)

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


# ── CLI ──────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost for bird radar tracks.")
    parser.add_argument("--train", default=None)
    parser.add_argument("--test", default=None)
    parser.add_argument("--out", default=next_version_dir("models/xgb_v1"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[SEED, SEED + 1, SEED + 2]
    )
    args = parser.parse_args()

    train_path = args.train or str(
        latest_version_file("features", "train_features.csv")
    )
    test_path = args.test or str(latest_version_file("features", "test_features.csv"))

    with PipelineLogger(args.out) as log:
        log.section("XGBoost Training")
        train(
            train_path=train_path,
            test_path=test_path,
            out_dir=args.out,
            n_splits=args.n_splits,
            seeds=args.seeds,
        )


if __name__ == "__main__":
    main()
