"""
tabpfn_ensemble.py — TabPFN for ensemble diversity.

Usage:
    python -m src.models.tabpfn_ensemble --lodo
    python -m src.models.tabpfn_ensemble --lodo --n-estimators 64
    python -m src.models.tabpfn_ensemble --lgbm-sub models/lgbm_v1/5/submission.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import average_precision_score, confusion_matrix

from src.utils import (
    TARGET_COL,
    TRACK_ID_COL,
    TRAIN_DROP_COLS,
    SEED,
    latest_version_file,
    next_version_dir,
    make_lodo_splits,
    PipelineLogger,
)
from src.models.ecological_priors import (
    apply_ecological_priors,
    summarize_adjustments,
    CLASSES as ECO_CLASSES,
)
from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import AutoTabPFNClassifier


def _feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = TRAIN_DROP_COLS | {TARGET_COL}
    return [c for c in df.columns if c not in exclude]


def _macro_map_detailed(y_true, y_prob, n_classes, class_names):
    """Compute macro-averaged mAP and per-class AP."""
    per_class = {}
    for i, cls in enumerate(class_names):
        binary = (y_true == i).astype(int)
        if binary.sum() == 0:
            per_class[cls] = float("nan")
        else:
            per_class[cls] = average_precision_score(binary, y_prob[:, i])
    valid = [v for v in per_class.values() if not np.isnan(v)]
    macro = float(np.mean(valid)) if valid else 0.0
    return macro, per_class


def run_tabpfn(
    train_path: str,
    test_path: str,
    out_dir: str,
    n_estimators: int = 8,
    blend_weight: float = 0.3,
    lgbm_submission_path: str | None = None,
    run_lodo: bool = False,
    eco_preset: str = "ecological_relative",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────
    print(f"[tabpfn] Loading {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"[tabpfn] Loading {test_path}")
    test_df = pd.read_csv(test_path)

    feat_cols = _feature_cols(train_df)
    feat_cols = [c for c in feat_cols if c in test_df.columns]
    print(
        f"[tabpfn] {len(feat_cols)} shared features, "
        f"{len(train_df)} train, {len(test_df)} test"
    )
    print(f"[tabpfn] n_estimators={n_estimators}")

    X_train = train_df[feat_cols].replace([np.inf, -np.inf], np.nan).values
    X_test = test_df[feat_cols].replace([np.inf, -np.inf], np.nan).values

    le = LabelEncoder()
    y_train = le.fit_transform(train_df[TARGET_COL].values)
    n_classes = len(le.classes_)
    ordered_classes = list(le.classes_)
    print(f"[tabpfn] Classes: {ordered_classes}")
    print(f"[tabpfn] Distribution:")
    for cls in ordered_classes:
        count = (train_df[TARGET_COL] == cls).sum()
        print(f"    {cls:<25s}  {count:>5d}  ({count/len(train_df)*100:.1f}%)")

    # ── Domain indices ────────────────────────────────────────────
    if "meta_timestamp_start" in train_df.columns:
        train_dates = pd.to_datetime(train_df["meta_timestamp_start"], utc=True).dt.date
        sorted_dates = sorted(train_dates.unique())
        date_to_idx = {d: i for i, d in enumerate(sorted_dates)}
        print(
            f"[tabpfn] Train domains: "
            f"{dict(zip(sorted_dates, range(len(sorted_dates))))}"
        )

    # ── Import TabPFN ─────────────────────────────────────────────

    is_drift_resilient = False
    from tabpfn import TabPFNClassifier

    print("[tabpfn] Found standard TabPFN v2.5")

    def _make_clf(use_auto=False):
        if is_drift_resilient:
            return TabPFNClassifier(
                device="cuda",
                N_ensemble_configurations=n_estimators,
            )
        elif use_auto:
            return AutoTabPFNClassifier(
                max_time=3600,
                presets="best_quality",
                device="cuda",
            )
        else:
            return TabPFNClassifier(device="cuda", n_estimators=n_estimators)

    def _fit_predict(clf, X_tr, y_tr, X_va):
        if is_drift_resilient:
            clf.fit(X_tr, y_tr, overwrite_warning=True)
        else:
            clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_va)

    def _fix_proba_shape(proba, y_tr, n_classes, n_samples):
        if proba.shape[1] >= n_classes:
            return proba
        full_proba = np.zeros((n_samples, n_classes))
        classes_present = np.unique(y_tr)
        for i, c in enumerate(classes_present):
            if i < proba.shape[1]:
                full_proba[:, c] = proba[:, i]
        return full_proba

    # ── LODO evaluation ───────────────────────────────────────────
    if run_lodo and "meta_timestamp_start" in train_df.columns:
        print("\n── TabPFN LODO Evaluation ──────────────────────────────")
        _lodo_df = train_df.copy()
        _lodo_df["date"] = pd.to_datetime(
            _lodo_df["meta_timestamp_start"], utc=True
        ).dt.date

        lodo_splits = make_lodo_splits(_lodo_df, check_balance=False)
        dates = sorted(_lodo_df["date"].unique())
        X_full = train_df[feat_cols].replace([np.inf, -np.inf], np.nan).values

        lodo_maps = []
        lodo_per_cls_all = {cls: [] for cls in ordered_classes}
        all_oof_proba = np.zeros((len(train_df), n_classes))
        all_oof_mask = np.zeros(len(train_df), dtype=bool)

        for fold, (tr_idx, va_idx) in enumerate(lodo_splits):
            date = dates[fold]
            t0 = time.time()

            X_tr, X_va = X_full[tr_idx], X_full[va_idx]
            y_tr, y_va = y_train[tr_idx], y_train[va_idx]

            try:
                clf_fold = _make_clf()
                proba = _fit_predict(clf_fold, X_tr, y_tr, X_va)
                proba = _fix_proba_shape(proba, y_tr, n_classes, len(va_idx))

                all_oof_proba[va_idx] = proba
                all_oof_mask[va_idx] = True

                fold_map, per_cls = _macro_map_detailed(
                    y_va, proba, n_classes, ordered_classes
                )
            except Exception as e:
                print(f"  LODO fold {fold} [{date}] FAILED: {e}")
                fold_map = float("nan")
                per_cls = {cls: float("nan") for cls in ordered_classes}

            elapsed = time.time() - t0
            lodo_maps.append(fold_map)

            for cls in ordered_classes:
                lodo_per_cls_all[cls].append(per_cls.get(cls, float("nan")))

            cls_str = "  ".join(
                f"{c[:4]}={'-.---' if np.isnan(v) else f'{v:.3f}'}"
                for c, v in per_cls.items()
            )
            print(
                f"  LODO fold {fold} [{date}]  n={len(va_idx):>4d}  "
                f"mAP={fold_map:.4f}  ({elapsed:.1f}s)"
            )
            print(f"    [{cls_str}]")

        # ── LODO Summary ──────────────────────────────────────────
        valid_maps = [m for m in lodo_maps if not np.isnan(m)]
        if valid_maps:
            lodo_mean = np.mean(valid_maps)
            lodo_std = np.std(valid_maps)
            print(f"\n  TabPFN LODO mean mAP: {lodo_mean:.4f} ± {lodo_std:.4f}")

            print(f"\n  Per-class AP (LODO mean):")
            print(f"  {'Class':<25s}  {'LODO AP':>8s}  {'std':>8s}")
            print(f"  {'─'*25}  {'─'*8}  {'─'*8}")
            for cls in ordered_classes:
                vals = [v for v in lodo_per_cls_all[cls] if not np.isnan(v)]
                if vals:
                    print(
                        f"  {cls:<25s}  {np.mean(vals):8.4f}  " f"{np.std(vals):8.4f}"
                    )
                else:
                    print(f"  {cls:<25s}  {'nan':>8s}  {'nan':>8s}")

            if all_oof_mask.all():
                y_pred_oof = np.argmax(all_oof_proba, axis=1)
                cm = confusion_matrix(
                    y_train, y_pred_oof, labels=list(range(n_classes))
                )
                cm_df = pd.DataFrame(
                    cm,
                    index=[f"true_{c}" for c in ordered_classes],
                    columns=[f"pred_{c}" for c in ordered_classes],
                )
                print(f"\n  LODO Confusion Matrix:")
                print(cm_df.to_string())
                cm_df.to_csv(out / "tabpfn_lodo_confusion_matrix.csv")

            lodo_results = {
                "lodo_mean_map": float(lodo_mean),
                "lodo_std_map": float(lodo_std),
                "lodo_fold_maps": lodo_maps,
                "n_estimators": n_estimators,
                "lodo_per_class_ap": {
                    cls: float(np.nanmean(lodo_per_cls_all[cls]))
                    for cls in ordered_classes
                },
            }
            with open(out / "tabpfn_lodo.json", "w") as f:
                json.dump(lodo_results, f, indent=2)
            print(f"\n  LODO results → {out / 'tabpfn_lodo.json'}")

    # ── Full training + test prediction ───────────────────────────
    print("\n── TabPFN Full Training ────────────────────────────────")
    t0 = time.time()

    try:
        clf = _make_clf(use_auto=True)
        test_proba = _fit_predict(clf, X_train, y_train, X_test)
        test_proba = _fix_proba_shape(test_proba, y_train, n_classes, len(X_test))
    except Exception as e:
        print(f"[tabpfn] Training/prediction failed: {e}")
        return

    elapsed = time.time() - t0
    print(f"  Training + prediction completed in {elapsed:.1f}s")

    test_pred_classes = np.argmax(test_proba, axis=1)
    print(f"\n  Test predicted class distribution (argmax):")
    for i, cls in enumerate(ordered_classes):
        count = (test_pred_classes == i).sum()
        mean_prob = test_proba[:, i].mean()
        print(
            f"    {cls:<25s}  n={count:>5d}  "
            f"({count/len(test_df)*100:5.1f}%)  "
            f"mean_prob={mean_prob:.4f}"
        )

    # ── Save TabPFN submission (raw) ──────────────────────────────
    tabpfn_sub = pd.DataFrame(test_proba, columns=ordered_classes)
    if TRACK_ID_COL in test_df.columns:
        tabpfn_sub.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
    tabpfn_sub.to_csv(out / "submission_tabpfn.csv", index=False)
    print(f"\n[tabpfn] Saved → {out / 'submission_tabpfn.csv'}")

    # ── Save TabPFN submission (ecological prior adjusted) ────────
    print(f"\n── Ecological Prior Adjustment (preset={eco_preset}) ───")
    eco_proba = apply_ecological_priors(test_proba, test_df, preset=eco_preset)
    summarize_adjustments(test_proba, eco_proba, test_df, ordered_classes)

    eco_sub = pd.DataFrame(eco_proba, columns=ordered_classes)
    if TRACK_ID_COL in test_df.columns:
        eco_sub.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
    eco_sub.to_csv(out / "submission_tabpfn_eco.csv", index=False)
    print(f"[tabpfn] Saved → {out / 'submission_tabpfn_eco.csv'}")

    # Also save aggressive variant for A/B testing
    if eco_preset == "ecological_relative":
        print(f"\n── Ecological Prior Adjustment (preset=ecological_absolute ───")
        eco_proba_agg = apply_ecological_priors(
            test_proba, test_df, preset="ecological_absolute"
        )
        summarize_adjustments(test_proba, eco_proba_agg, test_df, ordered_classes)
        eco_sub_agg = pd.DataFrame(eco_proba_agg, columns=ordered_classes)
        if TRACK_ID_COL in test_df.columns:
            eco_sub_agg.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
        eco_sub_agg.to_csv(out / "submission_tabpfn_eco_aggressive.csv", index=False)
        print(f"[tabpfn] Saved → {out / 'submission_tabpfn_eco_aggressive.csv'}")

    # ── Rank-average ensemble with LightGBM ───────────────────────
    if lgbm_submission_path and Path(lgbm_submission_path).exists():
        print(f"\n── Ensembling with {lgbm_submission_path} ─────────────")
        lgbm_sub = pd.read_csv(lgbm_submission_path)
        prob_cols = ordered_classes

        lgbm_ranks = lgbm_sub[prob_cols].rank(axis=0, method="average")
        tabpfn_ranks = tabpfn_sub[prob_cols].rank(axis=0, method="average")

        all_weights = sorted(
            set([blend_weight, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        )
        for bw in all_weights:
            blended = (1 - bw) * lgbm_ranks + bw * tabpfn_ranks
            blended_norm = blended / (len(blended) + 1)
            ens = pd.DataFrame(blended_norm, columns=prob_cols)
            if TRACK_ID_COL in test_df.columns:
                ens.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)

            if bw == blend_weight:
                ens.to_csv(out / "submission_ensemble.csv", index=False)
            ens.to_csv(out / f"submission_ensemble_bw{bw:.1f}.csv", index=False)

        print(f"[tabpfn] Ensemble saved for blend weights: {all_weights}")
        print(f"  Primary (bw={blend_weight}) → {out / 'submission_ensemble.csv'}")
    else:
        if lgbm_submission_path:
            print(f"[tabpfn] LightGBM submission not found: {lgbm_submission_path}")
        print("[tabpfn] Skipping ensemble")

    summary = {
        "n_features": len(feat_cols),
        "n_classes": n_classes,
        "classes": ordered_classes,
        "n_estimators": n_estimators,
        "is_drift_resilient": is_drift_resilient,
        "blend_weight": blend_weight,
        "eco_preset": eco_preset,
        "feature_columns": feat_cols,
    }
    with open(out / "tabpfn_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[tabpfn] Summary → {out / 'tabpfn_summary.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=None)
    parser.add_argument("--test", default=None)
    parser.add_argument("--out", default=str(next_version_dir("models/tabpfn")))
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=8,
        help="Number of TabPFN ensemble configs (default: 8, try 32/64)",
    )
    parser.add_argument(
        "--blend",
        type=float,
        default=0.3,
        help="TabPFN weight in ensemble (default: 0.3)",
    )
    parser.add_argument(
        "--lgbm-sub",
        default=None,
        help="Path to LightGBM submission.csv for ensembling",
    )
    parser.add_argument(
        "--lodo",
        action="store_true",
        default=False,
        help="Run LODO evaluation before full training",
    )
    parser.add_argument(
        "--eco-preset",
        default="ecological_relative",
        choices=["ecological_relative", "ecological_absolute"],
        help="Ecological prior preset (default: conservative)",
    )
    args = parser.parse_args()

    train_path = args.train or str(
        latest_version_file("features", "train_features.csv")
    )
    test_path = args.test or str(latest_version_file("features", "test_features.csv"))

    with PipelineLogger(args.out) as log:
        log.section("TabPFN Training")
        run_tabpfn(
            train_path=train_path,
            test_path=test_path,
            out_dir=args.out,
            n_estimators=args.n_estimators,
            blend_weight=args.blend,
            lgbm_submission_path=args.lgbm_sub,
            run_lodo=args.lodo,
            eco_preset=args.eco_preset,
        )


if __name__ == "__main__":
    main()
