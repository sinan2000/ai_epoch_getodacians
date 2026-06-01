# ═══════════════════════════════════════════════════════════════════════
# INTERVENTION 3: LODO Permutation Importance
# ═══════════════════════════════════════════════════════════════════════
#
# Standalone script. Run after training with:
#    python -m src.features.lodo_perm_importance
#
# Computes permutation importance under LODO CV. Features that are
# important in SGKF but NOT in LODO are temporal exploiters.
#
# Output: a ranked CSV of features with:
#   - mean_importance: average mAP drop across 7 LODO folds
#   - std_importance: variance across folds (high = unstable = suspect)
#   - sgkf_importance: standard SHAP/gain importance for comparison
#   - temporal_stability: mean / std ratio (higher = more robust)
# ───────────────────────────────────────────────────────────────────────

"""
lodo_perm_importance.py — LODO Permutation Importance for feature selection.
 
For each LODO fold (hold out one date):
    1. Train LightGBM on remaining 6 dates
    2. Predict on held-out date
    3. For each feature, shuffle it and re-predict
    4. Importance = mAP_original - mAP_shuffled
 
Features with high SGKF importance but low/unstable LODO importance
are temporal exploiters and should be dropped.
 
Usage:
    python -m src.features.lodo_perm_importance --features features/3/train_features.csv --n-repeats 3 --output features/3/lodo_perm_importance.csv
"""

import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import LabelEncoder
from src.utils import TRAIN_DROP_COLS

# Adjust these imports to match your project structure
# from src.utils import TARGET_COL, TRACK_ID_COL
TARGET_COL = "bird_group"
TRACK_ID_COL = "track_id"


def macro_map(y_true: np.ndarray, y_proba: np.ndarray, classes: np.ndarray) -> float:
    """Macro-averaged Mean Average Precision."""
    aps = []
    for c in range(len(classes)):
        binary = (y_true == c).astype(int)
        if binary.sum() == 0:
            continue
        aps.append(average_precision_score(binary, y_proba[:, c]))
    return float(np.mean(aps))


def run_lodo_perm_importance(
    df: pd.DataFrame,
    feature_cols: list,
    n_repeats: int = 3,
    lgb_params: dict = None,
) -> pd.DataFrame:
    """
    Compute permutation importance under LODO cross-validation.

    Returns DataFrame with columns:
        feature, mean_imp, std_imp, per_date_imps..., temporal_stability
    """
    if lgb_params is None:
        lgb_params = {
            "objective": "multiclass",
            "num_class": df[TARGET_COL].nunique(),
            "metric": "multi_logloss",
            "verbosity": -1,
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 10,
            "colsample_bytree": 0.7,
            "subsample": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }

    # Encode target
    le = LabelEncoder()
    df["_y"] = le.fit_transform(df[TARGET_COL])
    classes = le.classes_

    # Extract dates for LODO splits
    dates = pd.to_datetime(df["meta_timestamp_start"]).dt.date
    unique_dates = sorted(dates.unique())
    print(f"LODO folds: {len(unique_dates)} dates")
    print(f"Features: {len(feature_cols)}")

    # Storage: {feature: [importance_per_fold]}
    importances = {f: [] for f in feature_cols}

    for date in unique_dates:
        print(f"\\n── LODO fold: hold out {date} ──")
        val_mask = dates == date
        train_mask = ~val_mask

        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, "_y"]
        X_val = df.loc[val_mask, feature_cols]
        y_val = df.loc[val_mask, "_y"]


        if len(np.unique(y_val)) < 2:
            print(f"  Skipping — only {len(np.unique(y_val))} class(es) in val")
            for f in feature_cols:
                importances[f].append(np.nan)
            continue

        # Train model
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(X_train, y_train)

        # Baseline mAP on held-out date
        base_proba = model.predict_proba(X_val)
        base_map = macro_map(y_val.values, base_proba, classes)
        print(f"  Baseline mAP: {base_map:.4f} ({val_mask.sum()} samples)")

        # Permutation importance for each feature
        for fi, feat in enumerate(feature_cols):
            drops = []
            for _ in range(n_repeats):
                X_perm = X_val.copy()
                X_perm.iloc[:, fi] = np.random.permutation(X_perm.iloc[:, fi].values)
                perm_proba = model.predict_proba(X_perm)
                perm_map = macro_map(y_val.values, perm_proba, classes)
                drops.append(base_map - perm_map)

            importances[feat].append(float(np.mean(drops)))

        top5 = sorted(feature_cols, key=lambda f: importances[f][-1], reverse=True)[:5]
        print(f"  Top-5: {[(f, f'{importances[f][-1]:.4f}') for f in top5]}")

    df.drop(columns=["_y"], inplace=True)

    # Build results DataFrame
    results = []
    for f in feature_cols:
        imps = [v for v in importances[f] if not np.isnan(v)]
        if not imps:
            results.append(
                {
                    "feature": f,
                    "mean_imp": np.nan,
                    "std_imp": np.nan,
                    "temporal_stability": np.nan,
                }
            )
            continue

        mean_imp = np.mean(imps)
        std_imp = np.std(imps)
        stability = mean_imp / std_imp if std_imp > 0 else float("inf")

        row = {
            "feature": f,
            "mean_imp": mean_imp,
            "std_imp": std_imp,
            "temporal_stability": stability,
        }
        # Also store per-date values for inspection
        for i, date in enumerate(unique_dates):
            row[f"imp_{date}"] = (
                importances[f][i] if i < len(importances[f]) else np.nan
            )

        results.append(row)

    result_df = pd.DataFrame(results).sort_values("mean_imp", ascending=False)
    return result_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, help="Train features CSV")
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--output", default="lodo_perm_importance.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.features)

    # Identify feature columns (exclude metadata, target, track_id)
    meta_cols = [c for c in df.columns if c.startswith("meta_")]
    exclude = TRAIN_DROP_COLS | set(meta_cols + [TARGET_COL, TRACK_ID_COL])
    feature_cols = [c for c in df.columns if c not in exclude]

    print(f"Loaded {len(df)} rows, {len(feature_cols)} features")

    results = run_lodo_perm_importance(df, feature_cols, n_repeats=args.n_repeats)

    results.to_csv(args.output, index=False)
    print(f"\\nSaved → {args.output}")

    # Print summary
    print("\\n═══ LODO Permutation Importance Summary ═══")
    print("\\nTop 15 most important features (LODO-robust):")
    print(
        results.head(15)[
            ["feature", "mean_imp", "std_imp", "temporal_stability"]
        ].to_string(index=False)
    )

    print("\\nFeatures with NEGATIVE mean importance (actively harmful under LODO):")
    harmful = results[results["mean_imp"] < 0]
    if len(harmful) > 0:
        print(harmful[["feature", "mean_imp", "std_imp"]].to_string(index=False))
    else:
        print("  None")

    print("\\nLeast temporally stable features (high std / low stability):")
    unstable = (
        results[results["mean_imp"] > 0].sort_values("temporal_stability").head(10)
    )
    print(
        unstable[["feature", "mean_imp", "std_imp", "temporal_stability"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
