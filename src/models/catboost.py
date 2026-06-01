"""
catboost.py — CatBoost multiclass classifier for bird radar tracks.

Mirrors lgbm.py / xgb.py in structure:
    • Same CV splits (StratifiedGroupKFold, same seeds)
    • Same adversarial val holdout + sample weights
    • Same isotonic calibration on OOF scores

Key differences from LightGBM and XGBoost:
    • Ordered boosting: CatBoost uses a permutation-based scheme that
      reduces overfitting on small datasets — important for our 40
      Cormorant samples.
    • Symmetric (oblivious) decision trees: every node at the same depth
      uses the same split feature/threshold.  This is a fundamentally
      different tree structure that adds ensemble diversity.
    • Built-in class_weights parameter for multiclass (no manual sample
      weight computation needed for class balance — but we still multiply
      by adversarial shift weights).
    • auto_class_weights='Balanced' handles the class imbalance natively.

Usage:
    python -m src.models.catboost
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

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
    next_version_dir,
    PipelineLogger,
)

# ── CatBoost hyperparameters ─────────────────────────────────────────
# Deliberately different from both LightGBM and XGBoost:
#   • depth=8 with symmetric trees — fewer effective parameters per tree
#     than depth-8 asymmetric trees, so we can go deeper
#   • l2_leaf_reg=5 — CatBoost's primary regulariser (like reg_lambda)
#   • random_strength=2 — adds noise to split scores, reducing overfit
#   • learning_rate=0.03 with up to 2000 iterations
#   • auto_class_weights='Balanced' — CatBoost's native class balancing
_CATBOOST_BASE_PARAMS: Dict = dict(
    loss_function="MultiClass",
    eval_metric="MultiClass",
    depth=8,
    learning_rate=0.03,
    iterations=2000,
    l2_leaf_reg=5.0,
    random_strength=2.0,
    bagging_temperature=0.8,
    rsm=0.7,  # GPU mode does not support rsm for MultiClass
    auto_class_weights="Balanced",
    random_seed=SEED,
    thread_count=-1,
    verbose=0,
)

_EARLY_STOPPING_ROUNDS = 50


# ── Metric helpers (identical to lgbm.py / xgb.py) ──────────────────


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


# ── Isotonic calibration ─────────────────────────────────────────────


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


# ── Training pipeline ────────────────────────────────────────────────


def train(
    train_path: str,
    test_path: str,
    *,
    out_dir: str = "models/catboost_v1",
    n_splits: int = 5,
    seeds: List[int] = (SEED, SEED + 1, SEED + 2),
    cb_params: Optional[Dict] = None,
) -> Dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    params = {**_CATBOOST_BASE_PARAMS, **(cb_params or {})}

    # ── 1. Load data ─────────────────────────────────────────────────
    print(f"\n[train_catboost] Loading {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"  → {len(train_df)} rows, {len(train_df.columns)} cols")

    print(f"[train_catboost] Loading {test_path}")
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

    # ── 4. Generate CV splits (SAME seeds as LightGBM / XGBoost) ─────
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

    print("\n── OOF training ────────────────────────────────────────────")
    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va = X_cv.iloc[tr_idx], X_cv.iloc[va_idx]
        y_tr, y_va = y_cv[tr_idx], y_cv[va_idx]

        # CatBoost handles class balancing via auto_class_weights='Balanced'
        # in params.  We only pass adversarial shift weights as sample_weight.
        sw_tr = sw_cv[tr_idx]

        # CatBoost Pool objects are more efficient and handle NaN natively
        train_pool = Pool(X_tr, label=y_tr, weight=sw_tr)
        val_pool = Pool(X_va, label=y_va)

        model = CatBoostClassifier(**params)
        model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=_EARLY_STOPPING_ROUNDS,
            verbose=0,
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
    params_final = {**params, "iterations": best_n}

    final_model = CatBoostClassifier(**params_final)
    train_pool_full_cv = Pool(X_cv, label=y_cv, weight=sw_cv)
    final_model.fit(train_pool_full_cv, verbose=0)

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
    params_final_full = {**params, "iterations": best_n}
    final_model_full = CatBoostClassifier(**params_final_full)
    all_pool = Pool(X, label=y, weight=sample_weights_full)
    final_model_full.fit(all_pool, verbose=0)
    print(f"  Trained final model with iterations={best_n}")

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

    # ── 11. Test set predictions ──────────────────────────────────────
    print("\n── Test Predictions ────────────────────────────────────────")
    test_proba = final_model_full.predict_proba(X_test)
    test_proba_cal = calibrator.transform(test_proba)

    submission = pd.DataFrame(test_proba_cal, columns=ordered_classes)
    if TRACK_ID_COL in test_df.columns:
        submission.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
    submission.to_csv(out / "submission.csv", index=False)
    print(f"  Submission saved → {out / 'submission.csv'}  shape={submission.shape}")

    # ── 12. Save summary metrics ──────────────────────────────────────
    summary = {
        "model": "catboost",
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


# ── CLI ──────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CatBoost for bird radar tracks."
    )
    parser.add_argument("--train", default=None)
    parser.add_argument("--test", default=None)
    parser.add_argument("--out", default=next_version_dir("models/catboost_v1"))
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
        log.section("CatBoost Training")
        train(
            train_path=train_path,
            test_path=test_path,
            out_dir=args.out,
            n_splits=args.n_splits,
            seeds=args.seeds,
        )


if __name__ == "__main__":
    main()
