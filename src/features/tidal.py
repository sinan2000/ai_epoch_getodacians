"""
tidal.py — Tidal context features from Rijkswaterstaat water level data.

Loads 10-minute water level measurements from Eemshaven Waddenzee and
provides O(1) lookup by datetime.  Derives tidal state features that
are strong priors for wader classification (mass roost flights at high tide).

Data source: Rijkswaterstaat Waterinfo, station Eemshaven Waddenzee.
Format: CSV with semicolon separator, WAARNEMINGDATUM + WAARNEMINGTIJD
        columns, water height in cm NAP.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

NaN = float("nan")


class TidalLookup:
    """
    Loads Rijkswaterstaat tidal CSV once and provides fast lookup.

    Internally stores a sorted list of (datetime, water_level_cm) tuples
    and uses bisect for O(log n) nearest-time lookup.

    Parameters
    ----------
    csv_path : str | Path
        Path to the Rijkswaterstaat CSV (semicolon-separated).
    """

    def __init__(self, csv_path: str | Path):
        self._times: List[datetime] = []
        self._levels: List[float] = []
        self._load(Path(csv_path))

    def _load(self, path: Path) -> None:
        rows: List[Tuple[datetime, float]] = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                try:
                    date_str = row["WAARNEMINGDATUM"].strip()
                    time_str = row["WAARNEMINGTIJD"].strip()
                    val_str = row["NUMERIEKEWAARDE"].strip()
                except KeyError:
                    continue

                if not date_str or not time_str or not val_str:
                    continue

                try:
                    dt = datetime.strptime(
                        f"{date_str} {time_str}", "%d-%m-%Y %H:%M:%S"
                    )
                    level = float(val_str)
                except (ValueError, TypeError):
                    continue

                rows.append((dt, level))

        # Sort chronologically and deduplicate (take first per timestamp)
        rows.sort(key=lambda r: r[0])
        seen = set()
        for dt, level in rows:
            if dt not in seen:
                seen.add(dt)
                self._times.append(dt)
                self._levels.append(level)

        print(f"  [TidalLookup] Loaded {len(self._times)} water level measurements")
        if self._times:
            print(f"    Range: {self._times[0]} → {self._times[-1]}")

    def get_level(self, dt: datetime) -> Optional[float]:
        """
        Return interpolated water level (cm NAP) at the given datetime.
        Returns None if dt is outside the data range or data is empty.
        """
        import bisect

        if not self._times:
            return None

        idx = bisect.bisect_left(self._times, dt)

        if idx == 0:
            # Before first measurement — only use if within 15 min
            if (self._times[0] - dt).total_seconds() < 900:
                return self._levels[0]
            return None
        if idx >= len(self._times):
            if (dt - self._times[-1]).total_seconds() < 900:
                return self._levels[-1]
            return None

        # Linear interpolation between bracketing measurements
        t0, t1 = self._times[idx - 1], self._times[idx]
        l0, l1 = self._levels[idx - 1], self._levels[idx]
        gap = (t1 - t0).total_seconds()
        if gap <= 0 or gap > 3600:  # gap > 1h = data hole, don't interpolate
            return None
        frac = (dt - t0).total_seconds() / gap
        return l0 + frac * (l1 - l0)

    def get_rate(self, dt: datetime, window_min: int = 30) -> Optional[float]:
        """
        Rate of water level change (cm/hour) centered on dt.
        Uses ±window_min around dt.
        """
        before = self.get_level(dt - timedelta(minutes=window_min))
        after = self.get_level(dt + timedelta(minutes=window_min))
        if before is None or after is None:
            return None
        hours = (2 * window_min) / 60.0
        return (after - before) / hours

    def hours_since_high_tide(
        self, dt: datetime, search_hours: int = 8
    ) -> Optional[float]:
        """
        Hours since the most recent local high tide before dt.
        Searches backwards up to search_hours.
        Returns None if no peak found.
        """
        import bisect

        if len(self._times) < 3:
            return None

        idx = bisect.bisect_right(self._times, dt)
        # Walk backwards looking for a local maximum
        start_idx = max(0, idx - search_hours * 6)  # ~6 samples/hour at 10-min
        end_idx = min(len(self._levels), idx + 1)

        if end_idx - start_idx < 3:
            return None

        # Find the highest level in the search window
        best_idx = start_idx
        for i in range(start_idx, end_idx):
            if self._levels[i] > self._levels[best_idx]:
                best_idx = i

        # Verify it's a local max (not just the edge of window)
        if best_idx > start_idx and best_idx < end_idx - 1:
            if (
                self._levels[best_idx] >= self._levels[best_idx - 1]
                and self._levels[best_idx] >= self._levels[best_idx + 1]
            ):
                delta = (dt - self._times[best_idx]).total_seconds() / 3600.0
                if delta >= 0:
                    return delta

        return None
