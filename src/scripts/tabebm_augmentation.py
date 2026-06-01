"""Standalone TabEBM augmentation — run in .venv_tabebm"""

"""
venv with tabpfn==2.1.3 tabpfn-extensions==0.1.6

# Make sure you're in the tabebm venv
.venv_tabebm/Scripts/activate

python -m src.scripts.tabebm_augmentation --train features/13/train_features.csv --target-col bird_group --drop-cols track_id meta_timestamp_start meta_timestamp_end --min-samples 200 --out data/train_augmented_tabebm.csv --seed 42

"""


import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tabpfn_extensions.tabebm.tabebm import TabEBM, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--target-col", default="target")
    parser.add_argument("--drop-cols", nargs="*", default=[])
    parser.add_argument("--min-samples", type=int, default=200)
    parser.add_argument("--out", default="data/tabebm_augmented.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)

    train_df = pd.read_csv(args.train)
    exclude = set(args.drop_cols) | {args.target_col}
    feat_cols = [c for c in train_df.columns if c not in exclude]

    X = train_df[feat_cols].replace([np.inf, -np.inf], np.nan).values
    # TabEBM can't handle NaN — median impute
    from sklearn.impute import SimpleImputer

    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(X)

    le = LabelEncoder()
    y = le.fit_transform(train_df[args.target_col].values)
    n_classes = len(le.classes_)

    class_counts = np.bincount(y, minlength=n_classes)
    to_augment = [i for i in range(n_classes) if class_counts[i] < args.min_samples]

    if not to_augment:
        print("All classes above threshold. Saving original data.")
        train_df.to_csv(args.out, index=False)
        return

    max_needed = max(args.min_samples - class_counts[c] for c in to_augment)
    print(f"Generating up to {max_needed} synthetic samples per class...")

    ebm = TabEBM(max_data_size=10000)
    synthetic = ebm.generate(
        X=X,
        y=y,
        num_samples=int(max_needed),
        sgld_steps=200,
        sgld_step_size=0.1,
        sgld_noise_std=0.01,
        seed=args.seed,
    )

    rows = []
    for cls_idx in to_augment:
        key = f"class_{cls_idx}"
        if key not in synthetic:
            continue
        needed = args.min_samples - class_counts[cls_idx]
        syn_data = synthetic[key][:needed]
        cls_name = le.inverse_transform([cls_idx])[0]
        for row in syn_data:
            row_dict = {col: val for col, val in zip(feat_cols, row)}
            row_dict[args.target_col] = cls_name
            rows.append(row_dict)
        print(
            f"  {cls_name}: +{len(syn_data)} ({class_counts[cls_idx]} → {class_counts[cls_idx]+len(syn_data)})"
        )

    syn_df = pd.DataFrame(rows)
    augmented_df = pd.concat([train_df, syn_df], ignore_index=True)
    augmented_df.to_csv(args.out, index=False)
    print(
        f"Saved augmented data → {args.out} ({len(train_df)} → {len(augmented_df)} rows)"
    )


if __name__ == "__main__":
    main()
