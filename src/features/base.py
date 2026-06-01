"""
base.py — Abstract base class for all feature sets.

Design:
    1.  The main pipeline parses each track ONCE into a `TrackData` object.
    2.  Every FeatureSet receives that object and returns a flat dict of
        feature_name → float.
    3.  The pipeline merges all dicts into a single DataFrame row.

Add a new feature category by subclassing `BaseFeatureSet`, implementing
`compute()`, and registering the class in features/__init__.py.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ── Shared data container ────────────────────────────────────────────


@dataclass
class TrackData:
    """
    Pre-parsed representation of a single radar track.

    Built once per row in the main pipeline so every feature set
    can work with the same parsed data without re-decoding EWKB.
    """

    track_id: int

    # Elapsed seconds since track start for each point
    times: List[float]

    # Original CSV columns available at test time
    timestamp_start: str  # UTC string
    timestamp_end: str  # UTC string
    radar_bird_size: str  # "Large bird", "Medium bird", "Small bird", "Flock"
    airspeed: float  # m/s
    min_z: float  # m relative to radar height
    max_z: float  # m relative to radar height

    # Privileged training data (Defaults handle test-set absences)
    n_birds_observed: float = float("nan")
    observer_position_hex: str = ""
    bird_species: str = ""

    # Convenience: pre-split coordinate arrays (populated by factory)
    xs: List[float] = field(default_factory=list)  # UTM easting (m)
    ys: List[float] = field(default_factory=list)  # UTM northing (m)
    alts: List[float] = field(default_factory=list)
    rcss: List[float] = field(default_factory=list)
    lons: List[float] = field(default_factory=list)  # WGS-84 lon, reference only
    lats: List[float] = field(default_factory=list)  # WGS-84 lat, reference only

    @property
    def duration(self) -> float:
        """Track duration in seconds."""
        if not self.times:
            return 0.0
        return self.times[-1] - self.times[0]


# ── Abstract feature set ─────────────────────────────────────────────


class BaseFeatureSet(ABC):
    """
    Subclass this for each feature category.

    Contract:
        • `name`    — short identifier used to prefix column names.
        • `compute` — receives a TrackData, returns a flat dict of
                       {feature_name: float_value}.
                       Return NaN for features that can't be computed
                       (e.g. track too short for acceleration).
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short prefix, e.g. 'kin' for kinematics."""
        ...

    @abstractmethod
    def compute(self, track: TrackData) -> Dict[str, float]:
        """Compute all features for one track.  Keys should be
        prefixed with `self.name` + '_' for namespacing."""
        ...

    # ── Shared helpers available to all subclasses ────────────────

    @staticmethod
    def bearing_deg(x1, y1, x2, y2) -> float:
        """Bearing in degrees [0, 360) from point 1 → 2 in UTM space."""
        dx, dy = x2 - x1, y2 - y1
        return (math.degrees(math.atan2(dx, dy)) + 360) % 360

    @staticmethod
    def safe_div(a: float, b: float, default: float = float("nan")) -> float:
        """Division that returns *default* instead of raising on zero."""
        return a / b if b != 0 else default

    @staticmethod
    def angle_diff(a: float, b: float) -> float:
        """Smallest signed angle difference in degrees (−180, 180]."""
        d = (b - a) % 360
        if d > 180:
            d -= 360
        return d

    @staticmethod
    def linear_slope(xs: List[float], ys: List[float]) -> float:
        """Slope of ordinary least-squares line.  Returns NaN if < 2 points."""
        n = len(xs)
        if n < 2:
            return float("nan")
        x_mean = sum(xs) / n
        y_mean = sum(ys) / n
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
        den = sum((x - x_mean) ** 2 for x in xs)
        if den == 0:
            return float("nan")
        return num / den
