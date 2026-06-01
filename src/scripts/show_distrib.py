"""Print bird_group × month distribution table from training data."""

import sys
import pandas as pd


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "./train.csv"
    df = pd.read_csv(path)

    # Extract month from timestamp
    df["timestamp_start_radar_utc"] = pd.to_datetime(df["timestamp_start_radar_utc"])
    df["month"] = df["timestamp_start_radar_utc"].dt.strftime("%Y-%m")

    # Cross-tabulation: rows=bird_group, cols=month, values=count
    ct = pd.crosstab(df["bird_group"], df["month"], margins=True, margins_name="TOTAL")

    # Sort columns chronologically (TOTAL last)
    month_cols = sorted([c for c in ct.columns if c != "TOTAL"])
    ct = ct[month_cols + ["TOTAL"]]

    # Also build a percentage table (row-wise %)
    ct_pct = pd.crosstab(df["bird_group"], df["month"], normalize="index") * 100
    ct_pct = ct_pct[month_cols]

    # Print counts
    print("=" * 100)
    print("BIRD GROUP × MONTH — COUNTS")
    print("=" * 100)
    print(ct.to_string())

    print("\n")
    print("=" * 100)
    print("BIRD GROUP × MONTH — ROW % (distribution per group across months)")
    print("=" * 100)
    print(ct_pct.round(1).to_string())

    # Also print column-wise % (class distribution within each month)
    ct_col_pct = pd.crosstab(df["bird_group"], df["month"], normalize="columns") * 100
    ct_col_pct = ct_col_pct[month_cols]

    print("\n")
    print("=" * 100)
    print("BIRD GROUP × MONTH — COLUMN % (class distribution within each month)")
    print("=" * 100)
    print(ct_col_pct.round(1).to_string())


if __name__ == "__main__":
    main()
