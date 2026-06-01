"""
parse_knmi.py — Parse raw KNMI hourly text files and merge 3 stations
into a single clean weather CSV for feature engineering.

Station roles:
    277 Lauwersoog  (PRIMARY)  — closest to Eemshaven (~25 km), best for
                                  wind/temp/humidity/sunshine/precip
    280 Eelde       (FILL)     — most complete station in Groningen,
                                  provides P, VV, N, M, R, S (missing from 277)
    286 Nieuw Beerta (BACKUP)  — backup for wind/temp if 277 has gaps

Merge logic per (date, hour):
    1. Start with 277 as the base row
    2. For columns 277 doesn't have (P, VV, N, M, R, S, O, Y) → take from 280
    3. For any remaining NaN in 277 (rare) → fill from 286, then 280
    4. Convert all KNMI 0.1-unit values to real units
    5. Add derived features (wind components, cyclical encodings)

Usage:
    python parse_knmi.py --station-277 knmi/277_Lauwersoog.txt --station-280 knmi/280_Eelde.txt --station-286 knmi/286_Nieuw_Beerta.txt --output knmi/weather_hourly.csv --start 20230901 --end 20240601

Output columns:
    date, hour_utc, wind_dir_deg, wind_speed_ms, wind_speed_10min_ms,
    wind_gust_ms, wind_dir_sin, wind_dir_cos, temp_c, dewpoint_c,
    sunshine_h, radiation_jcm2, precip_duration_h, precip_mm,
    pressure_hpa, visibility_code, cloud_cover_octants, rel_humidity_pct,
    is_raining, is_fog, is_snow
"""

from __future__ import annotations

import argparse
import math
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── KNMI raw column names (from the header line) ────────────────────
RAW_COLS = [
    "STN", "YYYYMMDD", "HH", "DD", "FH", "FF", "FX",
    "T", "T10N", "TD", "SQ", "Q", "DR", "RH",
    "P", "VV", "N", "U", "WW", "IX",
    "M", "R", "S", "O", "Y",
]

# Columns that only Eelde (280) has — fill from there
EELDE_ONLY_COLS = {"P", "VV", "N", "M", "R", "S", "O", "Y"}


# ── Parsing ─────────────────────────────────────────────────────────

def _parse_val(s: str) -> Optional[float]:
    """Parse a KNMI value string. Empty → None, else float."""
    s = s.strip()
    if s == "":
        return None
    return float(s)


def read_station(path: str, start: str = "20230801", end: str = "20240601") -> Dict[Tuple[str, int], Dict[str, Optional[float]]]:
    """
    Read a KNMI hourly file, return {(date_str, hour): {col: value}}.

    Only rows where start <= YYYYMMDD <= end are kept.
    """
    rows: Dict[Tuple[str, int], Dict[str, Optional[float]]] = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip("\r\n")
            stripped = line.strip()
            # Skip header/comment lines
            if not stripped or stripped.startswith("#") or stripped.startswith("BRON") or stripped.startswith("SOURCE") or stripped.startswith("YYYY") or not stripped[0].isdigit():
                continue

            vals = [v.strip() for v in line.split(",")]
            if len(vals) < len(RAW_COLS):
                continue

            date_str = vals[1].strip()
            if not (start <= date_str <= end):
                continue

            hour = int(vals[2].strip())

            row = {}
            for i, col in enumerate(RAW_COLS):
                if i < len(vals):
                    row[col] = _parse_val(vals[i])
                else:
                    row[col] = None

            rows[(date_str, hour)] = row

    return rows


def merge_stations(
    primary: Dict[Tuple[str, int], Dict],
    fill: Dict[Tuple[str, int], Dict],
    backup: Dict[Tuple[str, int], Dict],
) -> Dict[Tuple[str, int], Dict]:
    """
    Merge 3 stations with priority: primary → fill → backup.

    - EELDE_ONLY_COLS always come from fill (280 Eelde)
    - Other NaNs in primary are filled from backup, then fill
    """
    all_keys = sorted(set(primary) | set(fill) | set(backup))
    merged = {}

    for key in all_keys:
        p = primary.get(key, {})
        f = fill.get(key, {})
        b = backup.get(key, {})

        row = {}
        for col in RAW_COLS:
            if col in EELDE_ONLY_COLS:
                # These columns → always from Eelde
                row[col] = f.get(col) if f.get(col) is not None else b.get(col)
            else:
                # Primary → backup → fill
                val = p.get(col)
                if val is None:
                    val = b.get(col)
                if val is None:
                    val = f.get(col)
                row[col] = val

        merged[key] = row

    return merged


# ── Conversion & derived features ───────────────────────────────────

def convert_row(raw: Dict[str, Optional[float]], date_str: str, hour: int) -> Dict[str, object]:
    """Convert a merged KNMI raw row to clean output with real units."""
    out: Dict[str, object] = {}

    # Date & hour
    out["date"] = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
    out["hour_utc"] = hour

    # Wind direction (degrees, 0=calm, 990=variable)
    dd = raw.get("DD")
    if dd is not None:
        if dd == 0:
            out["wind_dir_deg"] = 0
        elif dd == 990:
            out["wind_dir_deg"] = None  # variable — no meaningful direction
        else:
            out["wind_dir_deg"] = dd
    else:
        out["wind_dir_deg"] = None

    # Wind speeds (KNMI stores in 0.1 m/s → convert to m/s)
    out["wind_speed_ms"] = raw.get("FH") / 10.0 if raw.get("FH") is not None else None
    out["wind_speed_10min_ms"] = raw.get("FF") / 10.0 if raw.get("FF") is not None else None
    out["wind_gust_ms"] = raw.get("FX") / 10.0 if raw.get("FX") is not None else None

    # Wind direction cyclical encoding
    wd = out["wind_dir_deg"]
    if wd is not None and wd > 0:
        out["wind_dir_sin"] = round(math.sin(math.radians(wd)), 6)
        out["wind_dir_cos"] = round(math.cos(math.radians(wd)), 6)
    else:
        out["wind_dir_sin"] = None
        out["wind_dir_cos"] = None

    # Temperature (0.1 °C → °C)
    out["temp_c"] = raw.get("T") / 10.0 if raw.get("T") is not None else None
    out["dewpoint_c"] = raw.get("TD") / 10.0 if raw.get("TD") is not None else None

    # Sunshine (0.1 hours → hours; -1 means < 0.05, treat as 0)
    sq = raw.get("SQ")
    if sq is not None:
        out["sunshine_h"] = max(sq, 0) / 10.0
    else:
        out["sunshine_h"] = None

    # Radiation (J/cm², keep as-is)
    out["radiation_jcm2"] = raw.get("Q")

    # Precipitation duration (0.1 hours → hours)
    out["precip_duration_h"] = raw.get("DR") / 10.0 if raw.get("DR") is not None else None

    # Precipitation amount (0.1 mm → mm; -1 means < 0.05, treat as 0.025)
    rh = raw.get("RH")
    if rh is not None:
        out["precip_mm"] = 0.025 if rh == -1 else rh / 10.0
    else:
        out["precip_mm"] = None

    # Pressure (0.1 hPa → hPa)
    out["pressure_hpa"] = raw.get("P") / 10.0 if raw.get("P") is not None else None

    # Visibility (category code, keep as-is)
    out["visibility_code"] = raw.get("VV")

    # Cloud cover (octants, 9=sky invisible → treat as 8/overcast)
    n = raw.get("N")
    if n is not None:
        out["cloud_cover_octants"] = min(n, 8)
    else:
        out["cloud_cover_octants"] = None

    # Humidity (%, keep as-is)
    out["rel_humidity_pct"] = raw.get("U")

    # Boolean flags (0/1 from Eelde)
    out["is_raining"] = raw.get("R")
    out["is_fog"] = raw.get("M")
    out["is_snow"] = raw.get("S")

    return out


# ── Main pipeline ───────────────────────────────────────────────────

OUTPUT_COLS = [
    "date", "hour_utc",
    "wind_dir_deg", "wind_speed_ms", "wind_speed_10min_ms", "wind_gust_ms",
    "wind_dir_sin", "wind_dir_cos",
    "temp_c", "dewpoint_c",
    "sunshine_h", "radiation_jcm2",
    "precip_duration_h", "precip_mm",
    "pressure_hpa", "visibility_code", "cloud_cover_octants",
    "rel_humidity_pct",
    "is_raining", "is_fog", "is_snow",
]


def build_weather_csv(
    path_277: str,
    path_280: str,
    path_286: str,
    output_path: str,
    start: str = "20230801",
    end: str = "20240601",
):
    print(f"Reading station 277 (Lauwersoog) …")
    s277 = read_station(path_277, start, end)
    print(f"  → {len(s277)} hourly rows")

    print(f"Reading station 280 (Eelde) …")
    s280 = read_station(path_280, start, end)
    print(f"  → {len(s280)} hourly rows")

    print(f"Reading station 286 (Nieuw Beerta) …")
    s286 = read_station(path_286, start, end)
    print(f"  → {len(s286)} hourly rows")

    print(f"Merging (277 primary → 280 fill → 286 backup) …")
    merged = merge_stations(primary=s277, fill=s280, backup=s286)
    print(f"  → {len(merged)} merged hourly rows")

    # Convert and write
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    nan_counts = {c: 0 for c in OUTPUT_COLS}

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLS)
        writer.writeheader()

        for (date_str, hour) in sorted(merged.keys()):
            raw = merged[(date_str, hour)]
            out = convert_row(raw, date_str, hour)
            writer.writerow({k: out.get(k, "") if out.get(k) is not None else "" for k in OUTPUT_COLS})
            for c in OUTPUT_COLS:
                if out.get(c) is None:
                    nan_counts[c] += 1
            rows_written += 1

    print(f"\nSaved → {output_path}  ({rows_written} rows)")

    # Report coverage
    print(f"\n{'Column':<25s} {'Present':>8s}  {'Missing':>8s}  {'Coverage':>8s}")
    print("-" * 55)
    for c in OUTPUT_COLS:
        present = rows_written - nan_counts[c]
        pct = 100 * present / rows_written if rows_written > 0 else 0
        flag = " ⚠" if pct < 100 else ""
        print(f"  {c:<23s} {present:>8d}  {nan_counts[c]:>8d}  {pct:>7.1f}%{flag}")


def main():
    parser = argparse.ArgumentParser(description="Parse and merge KNMI hourly weather data.")
    parser.add_argument("--station-277", required=True, help="Path to 277_Lauwersoog.txt")
    parser.add_argument("--station-280", required=True, help="Path to 280_Eelde.txt")
    parser.add_argument("--station-286", required=True, help="Path to 286_Nieuw_Beerta.txt")
    parser.add_argument("--output", default="data/weather_hourly.csv", help="Output CSV path")
    parser.add_argument("--start", default="20230801", help="Start date YYYYMMDD")
    parser.add_argument("--end", default="20240601", help="End date YYYYMMDD")
    args = parser.parse_args()

    build_weather_csv(
        path_277=args.station_277,
        path_280=args.station_280,
        path_286=args.station_286,
        output_path=args.output,
        start=args.start,
        end=args.end,
    )


if __name__ == "__main__":
    main()