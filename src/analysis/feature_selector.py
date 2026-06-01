#!/usr/bin/env python3
"""
Feature Selector for TabPFN
============================
Takes the output from feature_audit.py and produces:
  1. A ranked feature list with composite scores
  2. Recommended feature sets at different sizes (35, 40, 45, 50, 55)
  3. Redundancy-aware selection (won't pick 2 from same cluster)
  4. A final recommended set with justification

Usage:
    python -m src.analysis.feature_selector --audit-dir audit_report/ --train features/7/train_features.csv --out selected_features/

Can also run standalone feature-addition experiments:
    python feature_selector.py --audit-dir audit_report/ --train path/to/train.csv \
        --test-additions --base-features current_42.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def load_audit(audit_dir):
    """Load all audit CSVs."""
    data = {}
    for fname in os.listdir(audit_dir):
        if fname.endswith(".csv"):
            key = fname.replace(".csv", "")
            data[key] = pd.read_csv(os.path.join(audit_dir, fname))
    return data


def build_composite_ranking(audit_data):
    """
    Combine discriminability, temporal safety, and shift stability into
    a single ranking, with redundancy-aware filtering.
    """
    disc = audit_data.get("a_discriminability_summary", pd.DataFrame())
    temp = audit_data.get("b_temporal_context", pd.DataFrame())
    shift = audit_data.get("c_train_test_shift", pd.DataFrame())
    corr_df = audit_data.get("d_correlation_matrix", pd.DataFrame())

    if disc.empty:
        raise ValueError("Need at least section A output")

    # Merge all signals
    merged = disc[["feature", "kruskal_H", "mutual_info", "max_cohens_d"]].copy()

    if not temp.empty:
        merged = merged.merge(
            temp[["feature", "temporal_class_ratio", "verdict"]],
            on="feature", how="left"
        )
    else:
        merged["temporal_class_ratio"] = 0.5
        merged["verdict"] = "OK"

    if not shift.empty:
        merged = merged.merge(
            shift[["feature", "ks_stat", "mean_shift_iqr"]],
            on="feature", how="left"
        )
    else:
        merged["ks_stat"] = 0.0
        merged["mean_shift_iqr"] = 0.0

    # Fill NaN
    merged["temporal_class_ratio"] = merged["temporal_class_ratio"].fillna(1.0)
    merged["ks_stat"] = merged["ks_stat"].fillna(0.5)

    # Composite score
    # Discriminability: normalize H to [0,1], MI already ~[0,1], max_d to [0,1]
    h_max = merged["kruskal_H"].max() if merged["kruskal_H"].max() > 0 else 1
    merged["disc_norm"] = (
        merged["kruskal_H"] / h_max * 0.4 +
        merged["mutual_info"] / max(merged["mutual_info"].max(), 0.01) * 0.3 +
        merged["max_cohens_d"] / max(merged["max_cohens_d"].max(), 0.01) * 0.3
    )

    # Safety: lower temporal ratio is better, lower KS is better
    merged["safety_norm"] = 1.0 / (
        1.0 + merged["temporal_class_ratio"].clip(0, 10) * 0.3 +
        merged["ks_stat"].clip(0, 1) * 0.7
    )

    # Bonus for temporal-safe features
    merged.loc[merged["verdict"] == "OK", "safety_norm"] *= 1.1

    # Penalty for temporal leakers
    merged.loc[merged["verdict"] == "TEMPORAL_LEAKER", "safety_norm"] *= 0.6

    # Final composite
    merged["composite"] = merged["disc_norm"] * merged["safety_norm"]
    merged = merged.sort_values("composite", ascending=False).reset_index(drop=True)

    return merged


def redundancy_filter(merged, corr_matrix_path, threshold=0.90):
    """
    Within clusters of highly correlated features, keep only the best-scoring one.
    Uses correlation matrix from audit section D.
    """
    if not os.path.exists(corr_matrix_path):
        print("  [WARN] No correlation matrix found, skipping redundancy filter")
        return merged

    corr = pd.read_csv(corr_matrix_path, index_col=0)
    features_in_corr = [f for f in merged["feature"] if f in corr.columns]

    if len(features_in_corr) < 2:
        return merged

    sub_corr = corr.loc[features_in_corr, features_in_corr].abs()
    dist = 1 - sub_corr.values
    np.fill_diagonal(dist, 0)
    dist = np.maximum(dist, 0)

    try:
        condensed = squareform(dist)
        Z = linkage(condensed, method="average")
        clusters = fcluster(Z, t=1 - threshold, criterion="distance")
    except Exception:
        return merged

    # Map features to clusters
    feat_cluster = dict(zip(features_in_corr, clusters))

    # For each cluster, keep the feature with highest composite
    score_map = dict(zip(merged["feature"], merged["composite"]))
    keep = set()
    dropped_for_redundancy = []

    from collections import defaultdict
    cluster_members = defaultdict(list)
    for f, c in feat_cluster.items():
        cluster_members[c].append(f)

    for cl_id, members in cluster_members.items():
        if len(members) == 1:
            keep.add(members[0])
        else:
            best = max(members, key=lambda f: score_map.get(f, 0))
            keep.add(best)
            for m in members:
                if m != best:
                    dropped_for_redundancy.append((m, best, round(sub_corr.loc[m, best], 3)))

    if dropped_for_redundancy:
        print(f"\n  Redundancy filter (ρ>{threshold}) dropped {len(dropped_for_redundancy)} features:")
        for dropped, kept, rho in dropped_for_redundancy[:15]:
            print(f"    DROP {dropped:<35} (ρ={rho:.3f} with {kept})")

    filtered = merged[merged["feature"].isin(keep) | ~merged["feature"].isin(features_in_corr)]
    return filtered.reset_index(drop=True)


def recommend_sets(merged, sizes=(35, 40, 45, 50, 55)):
    """Produce recommended feature sets at different sizes."""
    print(f"\n  Recommended feature sets:")
    sets = {}
    for n in sizes:
        feats = merged.head(n)["feature"].tolist()
        avg_composite = merged.head(n)["composite"].mean()
        min_composite = merged.iloc[n - 1]["composite"] if n <= len(merged) else 0
        sets[n] = feats
        print(f"    N={n}: avg_composite={avg_composite:.4f}, "
              f"weakest={min_composite:.4f}, "
              f"last_added={feats[-1] if feats else 'N/A'}")
    return sets


def main():
    parser = argparse.ArgumentParser(description="Feature Selector for TabPFN")
    parser.add_argument("--audit-dir", required=True, help="Path to audit_report/ directory")
    parser.add_argument("--train", help="Path to train.csv (for correlation filtering)")
    parser.add_argument("--out", default="selected_features", help="Output directory")
    parser.add_argument("--corr-threshold", type=float, default=0.90,
                        help="Correlation threshold for redundancy (default 0.90 for TabPFN)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("Loading audit results...")
    audit_data = load_audit(args.audit_dir)

    print("Building composite ranking...")
    merged = build_composite_ranking(audit_data)

    # Redundancy filter
    corr_path = os.path.join(args.audit_dir, "d_correlation_matrix.csv")
    filtered = redundancy_filter(merged, corr_path, threshold=args.corr_threshold)

    # Recommend sets
    sets = recommend_sets(filtered)

    # Save
    filtered.to_csv(f"{args.out}/ranked_features.csv", index=False)
    for n, feats in sets.items():
        with open(f"{args.out}/features_{n}.json", "w") as f:
            json.dump(feats, f, indent=2)

    # Save the recommended set (45 features) as the default
    default_n = 45
    recommended = sets.get(default_n, sets.get(40, list(sets.values())[0]))
    with open(f"{args.out}/recommended_features.json", "w") as f:
        json.dump(recommended, f, indent=2)

    print(f"\n  Default recommendation: {default_n} features")
    print(f"  Saved to {args.out}/recommended_features.json")

    # Summary: which dropped features should come back?
    from .feature_audit import CURRENT_FEATURES, LGBM_DROPPED
    current_set = set(CURRENT_FEATURES)
    recommended_set = set(recommended)

    added_back = recommended_set - current_set
    removed = current_set - recommended_set

    if added_back:
        print(f"\n  Features ADDED BACK from dropped pool:")
        for f in sorted(added_back):
            row = filtered[filtered["feature"] == f]
            if not row.empty:
                r = row.iloc[0]
                print(f"    + {f:<35} composite={r['composite']:.4f}")

    if removed:
        print(f"\n  Current features REMOVED:")
        for f in sorted(removed):
            row = merged[merged["feature"] == f]
            if not row.empty:
                r = row.iloc[0]
                reason = "temporal_leaker" if r.get("verdict") == "TEMPORAL_LEAKER" else "low_score"
                print(f"    - {f:<35} composite={r['composite']:.4f} ({reason})")


if __name__ == "__main__":
    main()