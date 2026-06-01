"""Show date and month coverage for train/test feature CSVs.

Usage:
python show_dates.py features/5/train_features.csv features/5/test_features.csv

"""

import sys
import pandas as pd


def main():
    train_path = sys.argv[1] if len(sys.argv) > 1 else "features/5/train_features.csv"
    test_path = sys.argv[2] if len(sys.argv) > 2 else "features/5/test_features.csv"

    for label, path in [("TRAIN", train_path), ("TEST", test_path)]:
        df = pd.read_csv(path)
        ts_col = [c for c in df.columns if "timestamp" in c.lower()]
        if not ts_col:
            print(
                f"{label}: no timestamp column found (cols: {list(df.columns)[:10]}...)"
            )
            continue
        col = ts_col[0]
        dt = pd.to_datetime(df[col], utc=True)
        dates = sorted(dt.dt.date.unique())
        months = sorted(set((d.year, d.month) for d in dates))

        print(f"\n{label} ({path})")
        print(f"  Rows: {len(df)}")
        print(f"  Dates ({len(dates)}):")
        for d in dates:
            n = (dt.dt.date == d).sum()
            print(f"    {d}  (n={n})")
        print(f"  Months: {', '.join(f'{y}-{m:02d}' for y, m in months)}")


if __name__ == "__main__":
    main()
