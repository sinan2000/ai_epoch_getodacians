"""
compare_columns.py — Compare column names of CSV1 with first-column values of CSV2.

Usage:
    python compare_columns.py <csv1> <csv2>

    csv1: columns of this file are treated as set A
    csv2: first column values (rows) of this file are treated as set B
"""

import sys
import pandas as pd


def main():
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <csv1> <csv2>")
        sys.exit(1)

    csv1, csv2 = sys.argv[1], sys.argv[2]

    set_a = set(pd.read_csv(csv1, nrows=0).columns)
    col0 = pd.read_csv(csv2, usecols=[0]).iloc[:, 0]
    set_b = set(col0.dropna().astype(str))

    shared = sorted(set_a & set_b)
    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)

    print(f"\n  CSV1 columns: {len(set_a)}")
    print(f"  CSV2 entries: {len(set_b)}")
    print(f"\n── Shared ({len(shared)}) ──")
    for x in shared:
        print(f"  {x}")
    print(f"\n── In CSV1 columns but NOT in CSV2 ({len(only_a)}) ──")
    for x in only_a:
        print(f"  {x}")
    print(f"\n── In CSV2 entries but NOT in CSV1 columns ({len(only_b)}) ──")
    for x in only_b:
        print(f"  {x}")


if __name__ == "__main__":
    main()