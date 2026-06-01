"""Show bird_group → bird_species mapping from training data."""

import sys
import pandas as pd


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "./train.csv"
    df = pd.read_csv(path)

    mapping = {}
    for _, row in df.iterrows():
        group = row.get("bird_group", None)
        species = row.get("bird_species", None)
        if group is None:
            print("No 'bird_group' column found")
            return
        if group not in mapping:
            mapping[group] = []
        if species and species not in mapping[group]:
            mapping[group].append(species)

    for group in sorted(mapping):
        species = sorted(mapping[group])
        print(f"\n{group} ({len(species)} species):")
        for s in species:
            n = ((df["bird_group"] == group) & (df["bird_species"] == s)).sum()
            print(f"  {s}  (n={n})")


if __name__ == "__main__":
    main()
