"""
tabpfn_pseudo.py — TabPFN with iterative pseudo-labeling.

Expands the training set with high-confidence test predictions from a
teacher TabPFN model, then retrains on the combined data. This gives
TabPFN access to bird behaviour from Dec, Feb, and May — months
completely absent from the original training data.

Ecological priors are used in TWO ways:
  1. Gatekeeping: reject pseudo-labels that contradict seasonal ecology
     (e.g., a "Songbird" pseudo-label in December)
  2. Post-processing: adjust final submission probabilities by season

! INITIALLY WAS DOING BAD ON ROUND 2 - YOU CAN TRY EVENTUALLY ONCE MORE

Usage:
    # Round 1: use best TabPFN submission as teacher (calibrated via eco aggresive)
    python -m src.models.tabpfn_pseudo --teacher models/tabpfn/4 --lodo

    # Round 2: use round-1 output as new teacher (self-training)
    python -m src.models.tabpfn_pseudo --teacher models/tabpfn_pseudo/0 --round 2 --lodo

    # Custom thresholds (JSON string)
    python -m src.models.tabpfn_pseudo --teacher models/tabpfn/4 --thresholds '{"Gulls": 0.70, "Pigeons": 0.95, "default": 0.80}'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import average_precision_score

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
    get_ecological_plausibility,
    summarize_adjustments,
    CLASSES as ECO_CLASSES,
)

# ── Default per-class confidence thresholds ───────────────────────
DEFAULT_THRESHOLDS = {
    "Gulls": 0.95,  # model over-predicts, be very strict
    "Songbirds": 0.90,  # over-represented in training
    "Clutter": 0.85,  # weird class, moderate strictness
    "Pigeons": 0.85,  # small class but distinct flight pattern
    "Waders": 0.80,  # need Dec/Feb/May representation
    "Birds of Prey": 0.80,  # rare, distinct radar signature
    "Geese": 0.75,  # desperately need winter pseudo-labels
    "Ducks": 0.75,  # rare, need winter representation
    "Cormorants": 0.70,  # rarest class, need every plausible one
}

ROUND2_THRESHOLDS = {
    "Gulls": 0.95,  # still dominant, strict
    "Songbirds": 0.85,  # better calibrated in R1
    "Clutter": 0.8,  # slight relax
    "Pigeons": 0.6,  # 24 predicted, zero passed
    "Waders": 0.6,  # 91 eco-preds, zero passed; big opportunity
    "Birds of Prey": 0.75,  # get more from unseen months
    "Geese": 0.7,  # R1 adds 49, sharper this time
    "Ducks": 0.65,  # Only 4 in R1, need more
    "Cormorants": 0.5,  # model limitation - try everything
}


def _feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = TRAIN_DROP_COLS | {TARGET_COL}
    return [c for c in df.columns if c not in exclude]


def _macro_map_detailed(y_true, y_prob, n_classes, class_names):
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


def build_pseudo_labels(
    teacher_path: str,
    test_df: pd.DataFrame,
    class_names: list[str],
    thresholds: dict[str, float],
    feat_cols: list[str],
    eco_gatekeep: bool = True,
    eco_preset: str = "ecological_relative",
) -> tuple[pd.DataFrame, dict]:
    """
    Filter test rows by per-class confidence thresholds and ecological
    plausibility, then return a DataFrame with pseudo-labeled rows.

    Args:
        teacher_path: path to teacher submission CSV
        test_df: test DataFrame with features and timestamp
        class_names: ordered class names
        thresholds: per-class confidence thresholds
        feat_cols: feature column names
        eco_gatekeep: if True, reject pseudo-labels that contradict
                      seasonal ecology (multiplier <= 0.4)
        eco_preset: which ecological preset to use for gatekeeping

    Returns:
        pseudo_df: DataFrame with feat_cols + TARGET_COL columns
        stats: dict with per-class selection counts
    """
    teacher = pd.read_csv(teacher_path)

    missing = [c for c in class_names if c not in teacher.columns]
    if missing:
        raise ValueError(f"Teacher submission missing columns: {missing}")

    probs = teacher[class_names].values
    probs = apply_ecological_priors(probs, test_df, preset="ecological_absolute")
    pred_idx = np.argmax(probs, axis=1)
    pred_conf = np.max(probs, axis=1)
    pred_class = [class_names[i] for i in pred_idx]

    # Get ecological plausibility mask
    if eco_gatekeep:
        plausible = get_ecological_plausibility(test_df, class_names, preset=eco_preset)
    else:
        plausible = np.ones((len(test_df), len(class_names)), dtype=bool)

    default_thresh = thresholds.get("default", 0.80)
    mask = np.zeros(len(test_df), dtype=bool)
    stats = {"total_test": len(test_df), "eco_gatekeep": eco_gatekeep, "per_class": {}}

    for j, cls_name in enumerate(class_names):
        thresh = thresholds.get(cls_name, default_thresh)
        cls_mask = np.array([p == cls_name for p in pred_class])
        conf_mask = pred_conf >= thresh

        # Ecological gatekeeping: reject if class is implausible for this month
        eco_mask = plausible[:, j]
        eco_rejected = cls_mask & conf_mask & ~eco_mask

        selected = cls_mask & conf_mask & eco_mask

        n_cls = cls_mask.sum()
        n_conf = (cls_mask & conf_mask).sum()
        n_eco_rejected = eco_rejected.sum()
        n_sel = selected.sum()

        stats["per_class"][cls_name] = {
            "predicted": int(n_cls),
            "above_threshold": int(n_conf),
            "eco_rejected": int(n_eco_rejected),
            "selected": int(n_sel),
            "threshold": float(thresh),
            "selection_rate": float(n_sel / n_cls) if n_cls > 0 else 0.0,
            "mean_conf_selected": (
                float(pred_conf[selected].mean()) if n_sel > 0 else 0.0
            ),
        }
        mask |= selected

    stats["total_selected"] = int(mask.sum())
    stats["total_eco_rejected"] = sum(
        s["eco_rejected"] for s in stats["per_class"].values()
    )
    stats["selection_rate"] = float(mask.sum() / len(test_df))

    pseudo_df = test_df.loc[mask, feat_cols].copy()
    pseudo_df[TARGET_COL] = [pred_class[i] for i in range(len(test_df)) if mask[i]]
    pseudo_df["_is_pseudo"] = True

    return pseudo_df, stats


def run_tabpfn_pseudo(
    train_path: str,
    test_path: str,
    teacher_path: str,
    out_dir: str,
    n_estimators: int = 8,
    thresholds: dict[str, float] | None = None,
    run_lodo: bool = False,
    pseudo_round: int = 1,
    eco_gatekeep: bool = True,
    eco_preset: str = "ecological_relative",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS if pseudo_round == 1 else ROUND2_THRESHOLDS

    # ── Load data ─────────────────────────────────────────────────
    print(f"[pseudo] Loading {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"[pseudo] Loading {test_path}")
    test_df = pd.read_csv(test_path)

    feat_cols = _feature_cols(train_df)
    feat_cols = [c for c in feat_cols if c in test_df.columns]

    le = LabelEncoder()
    le.fit(train_df[TARGET_COL].values)
    ordered_classes = list(le.classes_)
    n_classes = len(ordered_classes)

    print(
        f"[pseudo] {len(feat_cols)} features, {len(train_df)} train, {len(test_df)} test"
    )
    print(f"[pseudo] Classes: {ordered_classes}")
    print(f"[pseudo] Round {pseudo_round}, teacher: {teacher_path}")
    print(f"[pseudo] Ecological gatekeeping: {eco_gatekeep} (preset={eco_preset})")

    # ── Build pseudo-labels ───────────────────────────────────────
    print(f"\n── Pseudo-Label Generation (Round {pseudo_round}) ──────────────")
    pseudo_df, pl_stats = build_pseudo_labels(
        teacher_path=teacher_path,
        test_df=test_df,
        class_names=ordered_classes,
        thresholds=thresholds,
        feat_cols=feat_cols,
        eco_gatekeep=eco_gatekeep,
        eco_preset=eco_preset,
    )

    print(f"\n  Per-class pseudo-label selection:")
    print(
        f"  {'Class':<25s}  {'Pred':>5s}  {'Conf':>5s}  "
        f"{'EcoRej':>6s}  {'Sel':>5s}  {'Thresh':>6s}  {'MeanConf':>8s}"
    )
    print(f"  {'─'*25}  {'─'*5}  {'─'*5}  {'─'*6}  {'─'*5}  {'─'*6}  {'─'*8}")
    for cls in ordered_classes:
        s = pl_stats["per_class"][cls]
        print(
            f"  {cls:<25s}  {s['predicted']:>5d}  {s['above_threshold']:>5d}  "
            f"{s['eco_rejected']:>6d}  {s['selected']:>5d}  "
            f"{s['threshold']:>6.2f}  {s['mean_conf_selected']:>8.4f}"
        )
    print(
        f"\n  Total: {pl_stats['total_selected']}/{pl_stats['total_test']} selected "
        f"({pl_stats['selection_rate']:.1%}), "
        f"{pl_stats['total_eco_rejected']} eco-rejected"
    )

    # ── Combine train + pseudo-labeled data ───────────────────────
    train_df["_is_pseudo"] = False
    combined_cols = feat_cols + [TARGET_COL, "_is_pseudo"]
    combined_df = pd.concat(
        [train_df[combined_cols], pseudo_df[combined_cols]],
        ignore_index=True,
    )

    n_orig = len(train_df)
    n_pseudo = len(pseudo_df)
    n_combined = len(combined_df)
    print(
        f"\n  Combined dataset: {n_orig} original + {n_pseudo} pseudo = {n_combined} total"
    )

    print(f"\n  Combined class distribution:")
    print(
        f"  {'Class':<25s}  {'Original':>8s}  {'Pseudo':>8s}  {'Total':>8s}  {'%':>6s}"
    )
    print(f"  {'─'*25}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*6}")
    for cls in ordered_classes:
        n_o = (train_df[TARGET_COL] == cls).sum()
        n_p = (pseudo_df[TARGET_COL] == cls).sum() if len(pseudo_df) > 0 else 0
        n_t = n_o + n_p
        print(
            f"  {cls:<25s}  {n_o:>8d}  {n_p:>8d}  {n_t:>8d}  {n_t/n_combined*100:>5.1f}%"
        )

    # ── Prepare arrays ────────────────────────────────────────────
    X_combined = combined_df[feat_cols].replace([np.inf, -np.inf], np.nan).values
    y_combined = le.transform(combined_df[TARGET_COL].values)

    X_train_orig = train_df[feat_cols].replace([np.inf, -np.inf], np.nan).values
    y_train_orig = le.transform(train_df[TARGET_COL].values)

    X_test = test_df[feat_cols].replace([np.inf, -np.inf], np.nan).values

    # ── Import TabPFN ─────────────────────────────────────────────
    from tabpfn import TabPFNClassifier

    print("[pseudo] Found standard TabPFN v2.5")

    def _make_clf():
        return TabPFNClassifier(device="cuda", n_estimators=n_estimators)

    def _fit_predict(clf, X_tr, y_tr, X_va):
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

    # ── LODO evaluation (on original train only) ──────────────────
    if run_lodo and "meta_timestamp_start" in train_df.columns:
        print("\n── LODO Evaluation (Pseudo vs Baseline) ────────────────")
        _lodo_df = train_df.copy()
        _lodo_df["date"] = pd.to_datetime(
            _lodo_df["meta_timestamp_start"], utc=True
        ).dt.date

        lodo_splits = make_lodo_splits(_lodo_df, check_balance=False)
        dates = sorted(_lodo_df["date"].unique())

        X_orig_full = X_train_orig.copy()
        X_pseudo = pseudo_df[feat_cols].replace([np.inf, -np.inf], np.nan).values
        y_pseudo = le.transform(pseudo_df[TARGET_COL].values)

        lodo_baseline = []
        lodo_pseudo = []
        lodo_per_cls_baseline = {cls: [] for cls in ordered_classes}
        lodo_per_cls_pseudo = {cls: [] for cls in ordered_classes}

        for fold, (tr_idx, va_idx) in enumerate(lodo_splits):
            date = dates[fold]
            t0 = time.time()

            X_tr_base = X_orig_full[tr_idx]
            y_tr_base = y_train_orig[tr_idx]
            X_va = X_orig_full[va_idx]
            y_va = y_train_orig[va_idx]

            # Baseline
            try:
                clf_base = _make_clf()
                proba_base = _fit_predict(clf_base, X_tr_base, y_tr_base, X_va)
                proba_base = _fix_proba_shape(
                    proba_base, y_tr_base, n_classes, len(va_idx)
                )
                map_base, pcls_base = _macro_map_detailed(
                    y_va, proba_base, n_classes, ordered_classes
                )
            except Exception as e:
                print(f"  LODO fold {fold} [{date}] baseline FAILED: {e}")
                map_base = float("nan")
                pcls_base = {cls: float("nan") for cls in ordered_classes}

            # Pseudo-augmented
            try:
                if len(X_pseudo) > 0:
                    X_tr_pseudo = np.vstack([X_tr_base, X_pseudo])
                    y_tr_pseudo = np.concatenate([y_tr_base, y_pseudo])
                else:
                    X_tr_pseudo = X_tr_base
                    y_tr_pseudo = y_tr_base

                clf_pseudo = _make_clf()
                proba_pseudo = _fit_predict(clf_pseudo, X_tr_pseudo, y_tr_pseudo, X_va)
                proba_pseudo = _fix_proba_shape(
                    proba_pseudo, y_tr_pseudo, n_classes, len(va_idx)
                )
                map_pseudo, pcls_pseudo = _macro_map_detailed(
                    y_va, proba_pseudo, n_classes, ordered_classes
                )
            except Exception as e:
                print(f"  LODO fold {fold} [{date}] pseudo FAILED: {e}")
                map_pseudo = float("nan")
                pcls_pseudo = {cls: float("nan") for cls in ordered_classes}

            elapsed = time.time() - t0
            lodo_baseline.append(map_base)
            lodo_pseudo.append(map_pseudo)

            for cls in ordered_classes:
                lodo_per_cls_baseline[cls].append(pcls_base.get(cls, float("nan")))
                lodo_per_cls_pseudo[cls].append(pcls_pseudo.get(cls, float("nan")))

            delta = (
                map_pseudo - map_base
                if not (np.isnan(map_pseudo) or np.isnan(map_base))
                else float("nan")
            )
            sign = "+" if delta > 0 else ""
            print(
                f"  LODO fold {fold} [{date}]  n_va={len(va_idx):>4d}  "
                f"base={map_base:.4f}  pseudo={map_pseudo:.4f}  "
                f"Δ={sign}{delta:.4f}  ({elapsed:.1f}s)"
            )

        # LODO Summary
        valid_base = [m for m in lodo_baseline if not np.isnan(m)]
        valid_pseudo = [m for m in lodo_pseudo if not np.isnan(m)]

        if valid_base and valid_pseudo:
            mean_base = np.mean(valid_base)
            mean_pseudo = np.mean(valid_pseudo)
            delta_mean = mean_pseudo - mean_base

            print(f"\n  LODO Summary:")
            print(f"    Baseline mean mAP:  {mean_base:.4f} ± {np.std(valid_base):.4f}")
            print(
                f"    Pseudo   mean mAP:  {mean_pseudo:.4f} ± {np.std(valid_pseudo):.4f}"
            )
            print(
                f"    Delta:              {'+' if delta_mean > 0 else ''}{delta_mean:.4f}"
            )

            print(f"\n  Per-class AP comparison (LODO mean):")
            print(f"  {'Class':<25s}  {'Baseline':>8s}  {'Pseudo':>8s}  {'Delta':>8s}")
            print(f"  {'─'*25}  {'─'*8}  {'─'*8}  {'─'*8}")
            for cls in ordered_classes:
                b_vals = [v for v in lodo_per_cls_baseline[cls] if not np.isnan(v)]
                p_vals = [v for v in lodo_per_cls_pseudo[cls] if not np.isnan(v)]
                b_mean = np.mean(b_vals) if b_vals else float("nan")
                p_mean = np.mean(p_vals) if p_vals else float("nan")
                d = (
                    p_mean - b_mean
                    if not (np.isnan(b_mean) or np.isnan(p_mean))
                    else float("nan")
                )
                d_str = (
                    f"{'+' if d > 0 else ''}{d:.4f}" if not np.isnan(d) else "   nan"
                )
                print(f"  {cls:<25s}  {b_mean:8.4f}  {p_mean:8.4f}  {d_str:>8s}")

            lodo_results = {
                "round": pseudo_round,
                "teacher": teacher_path,
                "thresholds": thresholds,
                "eco_gatekeep": eco_gatekeep,
                "eco_preset": eco_preset,
                "n_pseudo": n_pseudo,
                "lodo_baseline_mean": float(mean_base),
                "lodo_pseudo_mean": float(mean_pseudo),
                "lodo_delta": float(delta_mean),
                "lodo_baseline_folds": lodo_baseline,
                "lodo_pseudo_folds": lodo_pseudo,
                "lodo_per_class_baseline": {
                    cls: float(np.nanmean(lodo_per_cls_baseline[cls]))
                    for cls in ordered_classes
                },
                "lodo_per_class_pseudo": {
                    cls: float(np.nanmean(lodo_per_cls_pseudo[cls]))
                    for cls in ordered_classes
                },
                "pseudo_label_stats": pl_stats,
            }
            with open(out / "pseudo_lodo.json", "w") as f:
                json.dump(lodo_results, f, indent=2)
            print(f"\n  LODO results → {out / 'pseudo_lodo.json'}")

    # ── Full training on combined data + test prediction ──────────
    print(f"\n── TabPFN Full Training (with {n_pseudo} pseudo-labels) ─────")
    t0 = time.time()

    try:
        clf = _make_clf()
        test_proba = _fit_predict(clf, X_combined, y_combined, X_test)
        test_proba = _fix_proba_shape(test_proba, y_combined, n_classes, len(X_test))
    except Exception as e:
        print(f"[pseudo] Training/prediction failed: {e}")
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

    # ── Save raw submission ───────────────────────────────────────
    sub = pd.DataFrame(test_proba, columns=ordered_classes)
    if TRACK_ID_COL in test_df.columns:
        sub.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
    sub.to_csv(out / "submission_tabpfn.csv", index=False)
    print(f"\n[pseudo] Saved → {out / 'submission_tabpfn.csv'}")

    # ── Save ecological prior adjusted submission ─────────────────
    print(f"\n── Ecological Prior Adjustment (preset={eco_preset}) ───")
    eco_proba = apply_ecological_priors(test_proba, test_df, preset=eco_preset)
    summarize_adjustments(test_proba, eco_proba, test_df, ordered_classes)

    eco_sub = pd.DataFrame(eco_proba, columns=ordered_classes)
    if TRACK_ID_COL in test_df.columns:
        eco_sub.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
    eco_sub.to_csv(out / "submission_tabpfn_eco.csv", index=False)
    print(f"[pseudo] Saved → {out / 'submission_tabpfn_eco.csv'}")

    # Also save aggressive variant
    if eco_preset == "ecological_relative":
        eco_proba_agg = apply_ecological_priors(
            test_proba, test_df, preset="ecological_absolute"
        )
        eco_sub_agg = pd.DataFrame(eco_proba_agg, columns=ordered_classes)
        if TRACK_ID_COL in test_df.columns:
            eco_sub_agg.insert(0, TRACK_ID_COL, test_df[TRACK_ID_COL].values)
        eco_sub_agg.to_csv(out / "submission_tabpfn_eco_aggressive.csv", index=False)
        print(f"[pseudo] Saved → {out / 'submission_tabpfn_eco_aggressive.csv'}")

    # ── Save summary ──────────────────────────────────────────────
    summary = {
        "round": pseudo_round,
        "teacher": teacher_path,
        "thresholds": thresholds,
        "eco_gatekeep": eco_gatekeep,
        "eco_preset": eco_preset,
        "n_features": len(feat_cols),
        "n_classes": n_classes,
        "n_original_train": n_orig,
        "n_pseudo_labels": n_pseudo,
        "n_combined": n_combined,
        "n_estimators": n_estimators,
        "classes": ordered_classes,
        "feature_columns": feat_cols,
        "pseudo_label_stats": pl_stats,
    }
    with open(out / "pseudo_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[pseudo] Summary → {out / 'pseudo_summary.json'}")


def main():
    parser = argparse.ArgumentParser(
        description="TabPFN with iterative pseudo-labeling"
    )
    parser.add_argument("--train", default=None)
    parser.add_argument("--test", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--teacher",
        required=True,
        help="Path to teacher submission CSV",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=8,
        help="Number of TabPFN ensemble configs (default: 8)",
    )
    parser.add_argument(
        "--round",
        type=int,
        default=1,
        help="Pseudo-labeling round (1=strict thresholds, 2=relaxed)",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default=None,
        help="JSON string of per-class thresholds",
    )
    parser.add_argument(
        "--lodo",
        action="store_true",
        default=False,
        help="Run LODO evaluation comparing baseline vs pseudo-augmented",
    )
    parser.add_argument(
        "--no-eco-gatekeep",
        action="store_true",
        default=False,
        help="Disable ecological gatekeeping of pseudo-labels",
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
    out_dir = args.out or str(next_version_dir("models/tabpfn_pseudo"))

    thresholds = None
    if args.thresholds:
        thresholds = json.loads(args.thresholds)

    with PipelineLogger(out_dir) as log:
        log.section("TabPFN Pseudo-Labeling")
        run_tabpfn_pseudo(
            train_path=train_path,
            test_path=test_path,
            teacher_path=args.teacher + "/submission_tabpfn.csv",
            out_dir=out_dir,
            n_estimators=args.n_estimators,
            thresholds=thresholds,
            run_lodo=args.lodo,
            pseudo_round=args.round,
            eco_gatekeep=not args.no_eco_gatekeep,
            eco_preset=args.eco_preset,
        )


if __name__ == "__main__":
    main()
