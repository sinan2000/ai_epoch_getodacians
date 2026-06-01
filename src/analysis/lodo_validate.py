#!/usr/bin/env python3
"""
LODO Validation for TabPFN Feature Sets
=========================================
Quick Leave-One-Date-Out validation of any proposed feature set with TabPFN.

Usage:
    python -m src.analysis.lodo_validate --train features/10/train_features.csv --features src/analysis/features_v1.json

    # Compare two feature sets:
    python -m src.analysis.lodo_validate --train features/11/train_features.csv --features src/analysis/features_v1.json --compare selected_features/features_55.json

    # Step-by-step feature addition:
    python lodo_validate.py --train path/to/train.csv \
        --features features_42.json --add-one kin_accel_std rcs_db_kurtosis kin_step_cv
"""

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")


def extract_date(ts_series):
    return pd.to_datetime(ts_series).dt.strftime("%Y-%m-%d")


def macro_map(y_true, y_proba, classes):
    """Compute macro-averaged Mean Average Precision."""
    aps = []
    for i, cls in enumerate(classes):
        binary = (y_true == i).astype(int)
        if binary.sum() == 0:
            continue
        ap = average_precision_score(binary, y_proba[:, i])
        aps.append(ap)
    return np.mean(aps)


def run_lodo(train_df, features, label_col="bird_group", n_estimators=8):
    """Run LODO cross-validation with TabPFN."""
    try:
        from tabpfn import TabPFNClassifier
    except ImportError:
        print("ERROR: TabPFN not installed. Install with: pip install tabpfn")
        return None

    le = LabelEncoder()
    y_all = le.fit_transform(train_df[label_col])
    classes = le.classes_
    n_classes = len(classes)

    dates = extract_date(train_df["meta_timestamp_start"])
    unique_dates = sorted(dates.unique())

    X = train_df[features].values.astype(np.float32)
    # Replace inf/nan
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    results = []
    all_oof_proba = np.zeros((len(train_df), n_classes))
    all_oof_mask = np.zeros(len(train_df), dtype=bool)

    for date in unique_dates:
        mask_val = (dates == date).values
        mask_train = ~mask_val

        X_tr, y_tr = X[mask_train], y_all[mask_train]
        X_val, y_val = X[mask_val], y_all[mask_val]

        # TabPFN has a sample limit — subsample if needed
        max_train = 3000
        if len(X_tr) > max_train:
            idx = np.random.RandomState(42).choice(len(X_tr), max_train, replace=False)
            X_tr, y_tr = X_tr[idx], y_tr[idx]

        clf = TabPFNClassifier(n_estimators=n_estimators)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_val)

        # Ensure all classes are represented in proba columns
        if proba.shape[1] < n_classes:
            full_proba = np.zeros((len(X_val), n_classes))
            present_classes = np.unique(y_tr)
            for i, pc in enumerate(present_classes):
                full_proba[:, pc] = proba[:, i]
            proba = full_proba

        all_oof_proba[mask_val] = proba
        all_oof_mask[mask_val] = True

        # Per-fold mAP
        fold_map = macro_map(y_val, proba, classes)
        n_val = mask_val.sum()

        # Per-class AP
        per_class_ap = {}
        for i, cls in enumerate(classes):
            binary = (y_val == i).astype(int)
            if binary.sum() > 0:
                per_class_ap[cls] = round(
                    average_precision_score(binary, proba[:, i]), 4
                )

        results.append(
            {
                "date": date,
                "n_val": n_val,
                "map": round(fold_map, 4),
                "per_class": per_class_ap,
            }
        )
        print(f"    {date}: n={n_val:>4}, mAP={fold_map:.4f}")

    # Overall LODO mAP
    overall = macro_map(y_all[all_oof_mask], all_oof_proba[all_oof_mask], classes)
    mean_fold = np.mean([r["map"] for r in results])

    print(f"\n  LODO mean mAP (fold-averaged): {mean_fold:.4f}")
    print(f"  LODO mAP (pooled OOF):         {overall:.4f}")

    # Per-class summary
    print(f"\n  Per-class LODO AP (pooled):")
    for i, cls in enumerate(classes):
        binary = (y_all[all_oof_mask] == i).astype(int)
        if binary.sum() > 0:
            ap = average_precision_score(binary, all_oof_proba[all_oof_mask, i])
            print(f"    {cls:<18}: {ap:.4f} (n={binary.sum()})")

    return {
        "mean_map": round(mean_fold, 4),
        "pooled_map": round(overall, 4),
        "folds": results,
        "n_features": len(features),
    }


def main():
    parser = argparse.ArgumentParser(description="LODO Validation for TabPFN")
    parser.add_argument("--train", required=True, help="Path to train.csv")
    parser.add_argument("--features", required=True, help="JSON file with feature list")
    parser.add_argument("--compare", help="Second JSON feature file to compare against")
    parser.add_argument(
        "--add-one", nargs="+", help="Features to test adding one at a time"
    )
    parser.add_argument("--n-estimators", type=int, default=8)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    with open(args.features) as f:
        base_features = json.load(f)

    # Filter to available
    available = [f for f in base_features if f in train_df.columns]
    missing = [f for f in base_features if f not in train_df.columns]
    if missing:
        print(f"[WARN] Missing features: {missing}")
    print(f"Base features: {len(available)}")

    print(f"\n{'='*60}")
    print(f"BASELINE ({len(available)} features)")
    print(f"{'='*60}")
    baseline = run_lodo(train_df, available, n_estimators=args.n_estimators)

    # Compare mode
    if args.compare:
        with open(args.compare) as f:
            compare_features = json.load(f)
        compare_avail = [f for f in compare_features if f in train_df.columns]
        print(f"\n{'='*60}")
        print(f"COMPARISON ({len(compare_avail)} features)")
        print(f"{'='*60}")
        compare_result = run_lodo(
            train_df, compare_avail, n_estimators=args.n_estimators
        )

        delta = compare_result["mean_map"] - baseline["mean_map"]
        print(f"\n  DELTA: {delta:+.4f} mAP")
        print(
            f"  {'IMPROVEMENT' if delta > 0.002 else 'NO IMPROVEMENT' if delta > -0.002 else 'DEGRADATION'}"
        )

    # Add-one mode
    if args.add_one:
        print(f"\n{'='*60}")
        print(f"STEP-BY-STEP FEATURE ADDITION")
        print(f"{'='*60}")
        additions = []
        for feat in args.add_one:
            if feat not in train_df.columns:
                print(f"\n  [SKIP] {feat} not in data")
                continue
            if feat in available:
                print(f"\n  [SKIP] {feat} already in base set")
                continue

            test_features = available + [feat]
            print(f"\n  Testing +{feat} ({len(test_features)} features):")
            result = run_lodo(train_df, test_features, n_estimators=args.n_estimators)
            delta = result["mean_map"] - baseline["mean_map"]
            verdict = (
                "KEEP" if delta > 0.002 else "NEUTRAL" if delta > -0.002 else "DROP"
            )
            additions.append({"feature": feat, "delta": delta, "verdict": verdict})
            print(f"  Δ = {delta:+.4f} → {verdict}")

        print(f"\n  === ADDITION SUMMARY ===")
        for a in sorted(additions, key=lambda x: x["delta"], reverse=True):
            print(f"    {a['feature']:<35} {a['delta']:+.4f}  {a['verdict']}")


if __name__ == "__main__":
    main()
