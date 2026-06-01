"""
ensemble.py — Rank-averaged ensemble of LightGBM + XGBoost + CatBoost.

Blending strategy: rank-average per class column.
    1. For each class, convert each model's calibrated probabilities to ranks
       (scipy.stats.rankdata, method='average').
    2. Average the ranks across models.
    3. Re-normalise each row to sum to 1.

Why rank-averaging instead of simple probability averaging?
    • Scale-invariant: each model's probability scale is different after
      isotonic calibration.  Rank-averaging is immune to this.
    • Robust to outliers: a single model assigning P=0.99 to a wrong class
      gets diluted by the other two models' rankings.
    • Empirically, rank-averaging consistently matches or outperforms
      simple averaging on Kaggle-style classification tasks.

The blender also supports simple probability averaging as a fallback /
comparison method, and reports both.

OOF evaluation:
    If the individual model directories contain OOF probability CSVs
    (saved during training), the blender computes macro mAP on the
    blended OOF predictions as well — giving a trustworthy CV estimate
    of ensemble performance before submitting.

Usage:
    # Default: blend latest lgbm_v1, xgb_v1, catboost_v1
    python -m src.models.ensemble

    # Custom model dirs
    python -m src.models.ensemble \
        --models models/lgbm_v1 models/xgb_v1 models/catboost_v1 \
        --out models/ensemble_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import LabelEncoder

from src.utils import TRACK_ID_COL, latest_version_dir, next_version_dir, PipelineLogger


# ── Blending methods ─────────────────────────────────────────────────


def rank_average_blend(
    submissions: List[pd.DataFrame],
    class_cols: List[str],
    weights: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Rank-average blend of multiple probability DataFrames.
    Row-normalization is INTENTIONALLY OMITTED to preserve the column-wise
    ordinality required to maximize macro mAP.
    """
    n_models = len(submissions)
    if weights is None:
        weights = [1.0 / n_models] * n_models
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    n_samples = len(submissions[0])
    blended = np.zeros((n_samples, len(class_cols)))

    for col_idx, col in enumerate(class_cols):
        for model_idx, sub in enumerate(submissions):
            # rankdata returns 1 to N. Divide by n_samples to scale to (0, 1]
            ranks = rankdata(sub[col].values, method="average") / n_samples
            blended[:, col_idx] += weights[model_idx] * ranks

    # DO NOT normalize rows here. Row-normalization alters the denominator per
    # sample and scrambles the column-wise ranking that mAP relies on.

    return pd.DataFrame(blended, columns=class_cols)


def simple_average_blend(
    submissions: List[pd.DataFrame],
    class_cols: List[str],
    weights: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Simple weighted probability average.

    Simpler than rank-averaging but sensitive to each model's probability
    scale.  Included as a comparison baseline.
    """
    n_models = len(submissions)
    if weights is None:
        weights = [1.0 / n_models] * n_models
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    n_samples = len(submissions[0])
    blended = np.zeros((n_samples, len(class_cols)))

    for model_idx, sub in enumerate(submissions):
        blended += weights[model_idx] * sub[class_cols].values

    # Normalise rows to sum to 1
    row_sums = blended.sum(axis=1, keepdims=True)
    blended = blended / np.where(row_sums > 0, row_sums, 1.0)

    return pd.DataFrame(blended, columns=class_cols)


# ── Metric helper ────────────────────────────────────────────────────


def macro_map_from_df(
    y_true: np.ndarray,
    prob_df: pd.DataFrame,
    classes: List[str],
    le: LabelEncoder,
) -> Tuple[float, Dict[str, float]]:
    """Compute macro mAP from a probability DataFrame."""
    per_class: Dict[str, float] = {}
    for cls in classes:
        if cls not in prob_df.columns:
            continue
        binary = (y_true == le.transform([cls])[0]).astype(int)
        per_class[cls] = average_precision_score(binary, prob_df[cls].values)
    return float(np.mean(list(per_class.values()))), per_class


# ── Main ensemble logic ──────────────────────────────────────────────


def ensemble(
    model_dirs: List[str],
    *,
    out_dir: str = "models/ensemble_v1",
    model_weights: Optional[List[float]] = None,
    train_features_path: Optional[str] = None,
) -> Dict:
    """
    Load submissions from each model directory, blend, and save.

    Parameters
    ----------
    model_dirs      : paths to model output directories, each containing
                      submission.csv and metrics.json
    out_dir         : output directory for the ensemble
    model_weights   : optional per-model weights for blending.
                      If None, uses equal weights.  Can also be set to
                      calibrated OOF mAP scores to weight better models
                      more heavily.
    train_features_path : path to train_features.csv for OOF evaluation
                          (optional — skips OOF eval if not provided)
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── 1. Load individual submissions and metrics ────────────────────
    submissions: List[pd.DataFrame] = []
    model_names: List[str] = []
    model_metrics: List[Dict] = []

    print(f"\n── Loading model submissions ────────────────────────────────")
    for mdir in model_dirs:
        mpath = Path(mdir)
        sub_path = mpath / "submission.csv"
        met_path = mpath / "metrics.json"

        if not sub_path.exists():
            print(f"  [WARN] {sub_path} not found — skipping {mdir}")
            continue

        sub = pd.read_csv(sub_path)
        submissions.append(sub)

        name = mpath.name
        model_names.append(name)

        if met_path.exists():
            with open(met_path) as f:
                metrics = json.load(f)
            model_metrics.append(metrics)
            cal_map = metrics.get("oof_macro_map_calibrated", "?")
            adv_map = metrics.get("adv_val_macro_map_calibrated", "?")
            model_type = metrics.get("model", "unknown")
            print(
                f"  {name:<20s}  type={model_type:<10s}  "
                f"OOF_cal={cal_map}  ADV_cal={adv_map}"
            )
        else:
            model_metrics.append({})
            print(f"  {name:<20s}  (no metrics.json)")

    if len(submissions) < 2:
        raise ValueError(
            f"Need at least 2 models to ensemble, found {len(submissions)}. "
            f"Searched: {model_dirs}"
        )

    # ── 2. Identify class columns and track_id ────────────────────────
    # Class columns are everything except track_id
    first_sub = submissions[0]
    class_cols = [c for c in first_sub.columns if c != TRACK_ID_COL]
    track_ids = (
        first_sub[TRACK_ID_COL].values if TRACK_ID_COL in first_sub.columns else None
    )

    # Verify all submissions have the same shape and columns
    for i, sub in enumerate(submissions[1:], 1):
        sub_class_cols = [c for c in sub.columns if c != TRACK_ID_COL]
        assert sub_class_cols == class_cols, (
            f"Model {model_names[i]} has different class columns: "
            f"{sub_class_cols} vs {class_cols}"
        )
        assert len(sub) == len(
            first_sub
        ), f"Model {model_names[i]} has {len(sub)} rows vs {len(first_sub)}"

    print(
        f"\n  → {len(submissions)} models, {len(class_cols)} classes, "
        f"{len(first_sub)} test samples"
    )

    # ── 3. Determine model weights ────────────────────────────────────
    if model_weights is None and all(
        "oof_macro_map_calibrated" in m for m in model_metrics
    ):
        # Auto-weight by calibrated OOF mAP — better models get more weight.
        # Using softmax-like transformation to avoid extreme weight ratios.
        raw_scores = [m["oof_macro_map_calibrated"] for m in model_metrics]
        # Temperature scaling: higher temp = more uniform weights
        temp = 0.05
        exp_scores = [np.exp(s / temp) for s in raw_scores]
        total = sum(exp_scores)
        model_weights = [s / total for s in exp_scores]
        print(f"\n  Auto-weights (from calibrated OOF mAP):")
        for name, w, s in zip(model_names, model_weights, raw_scores):
            print(f"    {name:<20s}  weight={w:.4f}  (mAP={s:.4f})")
    elif model_weights is None:
        model_weights = [1.0 / len(submissions)] * len(submissions)
        print(f"\n  Equal weights: {model_weights}")
    else:
        print(f"\n  Manual weights: {model_weights}")

    # ── 4. Blend ──────────────────────────────────────────────────────
    print(f"\n── Blending ────────────────────────────────────────────────")

    # Extract just the class probability columns for blending
    prob_dfs = [sub[class_cols] for sub in submissions]

    rank_blend = rank_average_blend(prob_dfs, class_cols, weights=model_weights)
    avg_blend = simple_average_blend(prob_dfs, class_cols, weights=model_weights)

    # ── 5. OOF evaluation ─────────────────────────────────────────────
    print(f"\n── OOF Ensemble Evaluation ──────────────────────────────────")

    oof_dfs: List[pd.DataFrame] = []
    for mdir, name in zip(model_dirs, model_names):
        oof_path = Path(mdir) / "oof_proba.csv"
        if oof_path.exists():
            oof_dfs.append(pd.read_csv(oof_path))
            print(f"  Loaded OOF from {name}")
        else:
            print(f"  [WARN] {oof_path} not found — skipping OOF evaluation")

    if len(oof_dfs) == len(submissions) and len(oof_dfs) >= 2:
        # All models have OOF arrays and they share the same CV rows
        # Verify y_true alignment
        y_true_oof = oof_dfs[0]["y_true"].values
        for i, odf in enumerate(oof_dfs[1:], 1):
            assert np.array_equal(
                y_true_oof, odf["y_true"].values
            ), f"y_true mismatch between model 0 and model {i}"

        le_oof = LabelEncoder()
        le_oof.fit(class_cols)

        # Extract probability-only columns
        oof_prob_dfs = [odf[class_cols] for odf in oof_dfs]

        # Rank-average blend on OOF
        oof_rank_blend = rank_average_blend(
            oof_prob_dfs, class_cols, weights=model_weights
        )
        oof_avg_blend = simple_average_blend(
            oof_prob_dfs, class_cols, weights=model_weights
        )

        # Compute macro mAP for each blend and each individual model
        print(f"\n  {'Model':<25s}  {'OOF mAP':>10s}")
        print(f"  {'─' * 25}  {'─' * 10}")

        for name, odf in zip(model_names, oof_prob_dfs):
            ind_map, _ = macro_map_from_df(y_true_oof, odf, class_cols, le_oof)
            print(f"  {name:<25s}  {ind_map:10.4f}")

        rank_map, rank_per_cls = macro_map_from_df(
            y_true_oof, oof_rank_blend, class_cols, le_oof
        )
        avg_map, avg_per_cls = macro_map_from_df(
            y_true_oof, oof_avg_blend, class_cols, le_oof
        )

        print(f"  {'ensemble_rank_avg':<25s}  {rank_map:10.4f}")
        print(f"  {'ensemble_simple_avg':<25s}  {avg_map:10.4f}")

        print(f"\n  Per-class AP (rank-averaged ensemble OOF):")
        for cls, ap in sorted(rank_per_cls.items(), key=lambda x: -x[1]):
            print(f"    {cls:<25s}  {ap:.4f}")

        # Store in summary
        oof_ensemble_metrics = {
            "oof_rank_avg_macro_map": rank_map,
            "oof_simple_avg_macro_map": avg_map,
            "oof_rank_avg_per_class_ap": rank_per_cls,
            "oof_simple_avg_per_class_ap": avg_per_cls,
        }
    else:
        print(f"\n  [SKIP] OOF evaluation requires oof_proba.csv from all models.")
        print(f"  Re-train models to generate OOF files.")
        oof_ensemble_metrics = {}

    # ── Individual Model Performance ──────────────────────────────────
    print(f"\n── Individual Model Performance ─────────────────────────────")
    for name, metrics in zip(model_names, model_metrics):
        if not metrics:
            continue
        cal = metrics.get("oof_macro_map_calibrated", "?")
        adv = metrics.get("adv_val_macro_map_calibrated", "?")
        per_cls = metrics.get("calibrated_per_class_ap", {})

        print(f"\n  {name}:")
        print(f"    OOF mAP (calibrated) : {cal}")
        print(f"    ADV mAP (calibrated) : {adv}")
        if per_cls:
            weakest = sorted(per_cls.items(), key=lambda x: x[1])[:3]
            print(f"    Weakest classes: ", end="")
            print(", ".join(f"{c}={v:.3f}" for c, v in weakest))

    # ── 6. Save submissions ───────────────────────────────────────────
    print(f"\n── Saving ──────────────────────────────────────────────────")

    for blend_name, blend_df in [("rank_avg", rank_blend), ("simple_avg", avg_blend)]:
        final = blend_df.copy()
        if track_ids is not None:
            final.insert(0, TRACK_ID_COL, track_ids)

        out_path = out / f"submission_{blend_name}.csv"
        final.to_csv(out_path, index=False)
        print(f"  {blend_name:<15s} → {out_path}  shape={final.shape}")

    # Primary submission is rank-averaged (as recommended by the plan)
    primary = rank_blend.copy()
    if track_ids is not None:
        primary.insert(0, TRACK_ID_COL, track_ids)
    primary.to_csv(out / "submission.csv", index=False)
    print(f"  {'PRIMARY':<15s} → {out / 'submission.csv'}")

    # ── 7. Save ensemble metadata ─────────────────────────────────────
    summary = {
        "models": model_names,
        "model_dirs": [str(p) for p in model_dirs],
        "model_weights": model_weights,
        "blend_method": "rank_average (primary), simple_average (comparison)",
        "n_models": len(submissions),
        "n_test_samples": len(first_sub),
        "class_columns": class_cols,
        "individual_metrics": {
            name: {
                "oof_macro_map_calibrated": m.get("oof_macro_map_calibrated"),
                "adv_val_macro_map_calibrated": m.get("adv_val_macro_map_calibrated"),
            }
            for name, m in zip(model_names, model_metrics)
        },
        "oof_ensemble_metrics": oof_ensemble_metrics,
    }
    with open(out / "ensemble_meta.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Metadata → {out / 'ensemble_meta.json'}")
    print(f"  All artefacts saved to {out}/")

    return summary


# ── CLI ──────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Blend LightGBM + XGBoost + CatBoost submissions."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            latest_version_dir("models/lgbm_v1"),
            latest_version_dir("models/xgb_v1"),
            latest_version_dir("models/catboost_v1"),
        ],
        help="Paths to model output directories",
    )
    parser.add_argument(
        "--out",
        default=next_version_dir("models/ensemble_v1"),
        help="Output directory (default: models/ensemble_v1)",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Manual per-model weights (default: auto from OOF mAP)",
    )
    args = parser.parse_args()

    with PipelineLogger(args.out) as log:
        log.section("Ensemble Blending")
        ensemble(
            model_dirs=args.models,
            out_dir=args.out,
            model_weights=args.weights,
        )


if __name__ == "__main__":
    main()
