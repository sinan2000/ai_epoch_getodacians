"""
weather.py — Weather context features joined from KNMI hourly data.

Motivation
----------
Bird flight behaviour is strongly modulated by atmospheric conditions:

  • Tailwind support   — migrants accelerate with tailwinds, abort in headwinds.
                         Geese and waders show a tight tailwind preference; small
                         songbirds are more opportunistic.
  • Crosswind          — quantifies lateral drift load; high crosswind discourages
                         departure regardless of species.
  • Wind support       — ground_speed − airspeed captures the net benefit/cost a
                         bird experiences from the prevailing wind *along its actual
                         heading*.  A positive value means the wind is helping; it
                         is season-invariant because it encodes the flight context
                         rather than the raw meteorological state.
  • Temperature        — proxy for thermal availability (raptors) and migration
                         trigger (songbirds move when cold fronts pass).
  • Visibility         — low visibility suppresses nocturnal migration; fog and
                         mist are strong deterrents.
  • Precipitation      — rain / snow strongly suppresses migration and foraging
                         flight; predators may continue.
  • Cloud cover        — overcast skies suppress solar thermal production (no
                         raptor soaring); they also increase nocturnally migrating
                         species' radar coverage at altitude.
  • Pressure tendency  — a falling barometer signals an approaching low-pressure
                         system; birds often depart just ahead of it.

Design notes
------------
* Weather data is joined by matching the track's UTC start hour to a row in
  weather_hourly.csv (nearest-hour lookup).  This is accurate to ±30 min
  — sufficient for hourly KNMI data.
* All derived features (tailwind, crosswind, wind support) are computed here
  from the raw weather + track data so that the weather CSV stays generic
  and reusable.
* Variable wind direction (KNMI code 990) is stored as NaN in wind_dir_deg;
  we propagate NaN for direction-dependent features rather than guessing.
* Features that duplicate raw CSV columns (e.g. wind_speed_ms) are *also*
  included so the model receives weather context even without kinematics.
* All angular arithmetic uses the standard meteorological convention:
  wind direction = direction the wind is coming FROM (0° = from North).
  Flight heading = direction the bird is going TOWARD (from KinFeatures).
"""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

from . import BaseFeatureSet, TrackData

NaN = float("nan")


# ── Weather lookup table ─────────────────────────────────────────────


class WeatherLookup:
    """
    Loads weather_hourly.csv once and provides O(1) lookups by (date, hour).

    Parameters
    ----------
    csv_path : str | Path
        Path to the weather_hourly.csv produced by parse_knmi.py.

    Usage
    -----
    lookup = WeatherLookup("knmi/weather_hourly.csv")
    row = lookup.get("2023-09-15", 21)   # date string, UTC hour 1-24
    """

    def __init__(self, csv_path: str | Path):
        self._table: Dict[Tuple[str, int], Dict[str, Optional[float]]] = {}
        self._load(Path(csv_path))

    def _load(self, path: Path) -> None:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                date = row["date"].strip()
                try:
                    hour = int(row["hour_utc"])
                except ValueError:
                    continue
                parsed: Dict[str, Optional[float]] = {}
                for k, v in row.items():
                    if k in ("date", "hour_utc"):
                        continue
                    s = v.strip()
                    parsed[k] = float(s) if s != "" else None
                self._table[(date, hour)] = parsed

    def get(self, date: str, hour: int) -> Dict[str, Optional[float]]:
        """
        Return the weather row for *date* (YYYY-MM-DD) and *hour* (UTC, 1-24).

        Returns an empty dict if the row is not found.
        """
        return self._table.get((date, hour), {})


# ── Feature set ──────────────────────────────────────────────────────


class WeatherFeatures(BaseFeatureSet):
    """
    Weather context features for one radar track.

    Requires a WeatherLookup to be injected at construction time so that
    the CSV is loaded once per pipeline run, not once per track.

    Parameters
    ----------
    lookup : WeatherLookup
        Pre-loaded weather table.
    """

    def __init__(self, lookup: WeatherLookup, tidal: Optional["TidalLookup"]):
        self._lookup = lookup
        self._tidal = tidal

    @property
    def name(self) -> str:
        return "wx"

    def compute(self, track: TrackData) -> Dict[str, float]:
        p = "wx_"
        feats: Dict[str, float] = {}

        # ── Resolve UTC hour from track start timestamp ───────────────
        # timestamp_start is a UTC string; KNMI hours are 1-24 (hour=1
        # means 00:01-01:00 UTC, matching the KNMI convention).
        date_str, hour = self._parse_timestamp(track.timestamp_start)
        if date_str is None:
            return self._fill_nans(p)

        wx = self._lookup.get(date_str, hour)
        if not wx:
            return self._fill_nans(p)

        # ── Raw weather scalars ───────────────────────────────────────
        # These are included directly so the model has the full atmospheric
        # state even without kinematics.

        wind_speed = wx.get("wind_speed_ms")  # FH, m/s
        wind_dir_deg = wx.get("wind_dir_deg")  # DD, degrees FROM
        temp_c = wx.get("temp_c")
        dewpoint_c = wx.get("dewpoint_c")
        pressure_hpa = wx.get("pressure_hpa")
        visibility = wx.get("visibility_code")
        cloud_cover = wx.get("cloud_cover_octants")
        rel_humidity = wx.get("rel_humidity_pct")
        precip_mm = wx.get("precip_mm")
        precip_dur = wx.get("precip_duration_h")
        sunshine_h = wx.get("sunshine_h")
        radiation = wx.get("radiation_jcm2")
        wind_gust = wx.get("wind_gust_ms")
        is_raining = wx.get("is_raining")
        is_fog = wx.get("is_fog")
        is_snow = wx.get("is_snow")
        wind_dir_sin = wx.get("wind_dir_sin")
        wind_dir_cos = wx.get("wind_dir_cos")

        feats[f"{p}wind_speed_ms"] = _f(wind_speed)
        feats[f"{p}wind_gust_ms"] = _f(wind_gust)
        feats[f"{p}wind_dir_deg"] = _f(wind_dir_deg)
        feats[f"{p}wind_dir_sin"] = _f(wind_dir_sin)
        feats[f"{p}wind_dir_cos"] = _f(wind_dir_cos)
        feats[f"{p}temp_c"] = _f(temp_c)
        feats[f"{p}dewpoint_c"] = _f(dewpoint_c)
        feats[f"{p}pressure_hpa"] = _f(pressure_hpa)
        feats[f"{p}visibility_code"] = _f(visibility)
        feats[f"{p}cloud_cover_octants"] = _f(cloud_cover)
        feats[f"{p}rel_humidity_pct"] = _f(rel_humidity)
        feats[f"{p}precip_mm"] = _f(precip_mm)
        feats[f"{p}precip_duration_h"] = _f(precip_dur)
        feats[f"{p}sunshine_h"] = _f(sunshine_h)
        feats[f"{p}radiation_jcm2"] = _f(radiation)
        feats[f"{p}is_raining"] = _f(is_raining)
        feats[f"{p}is_fog"] = _f(is_fog)
        feats[f"{p}is_snow"] = _f(is_snow)

        # ── Derived: dew-point depression → humidity proxy ────────────
        # Smaller depression → air near saturation → fog / mist likely.
        if temp_c is not None and dewpoint_c is not None:
            feats[f"{p}dewpoint_depression_c"] = temp_c - dewpoint_c
        else:
            feats[f"{p}dewpoint_depression_c"] = NaN

        # ── Derived: wind components relative to flight heading ───────
        #
        # Flight heading is taken from KinFeatures (mean bearing over the
        # track).  We recompute it here directly from track coordinates so
        # that WeatherFeatures is self-contained and can be used without
        # KinFeatures being present in the pipeline.
        #
        # Convention:
        #   wind_dir_deg = direction wind is coming FROM (meteorological)
        #   flight_heading = direction bird is going TOWARD
        #
        # Wind vector (U, V) in the "toward" convention:
        #   U_wind = wind_speed × sin(wind_from + 180°)   [eastward]
        #   V_wind = wind_speed × cos(wind_from + 180°)   [northward]
        #
        # Tailwind  = projection of wind vector onto flight heading
        # Crosswind = component perpendicular to flight heading (unsigned)
        #
        flight_heading = self._mean_heading(track)

        if (
            wind_speed is not None
            and wind_dir_deg is not None
            and not math.isnan(flight_heading)
        ):

            # Wind direction the wind is GOING toward (opposite of FROM)
            wind_to_deg = (wind_dir_deg + 180.0) % 360.0

            # Angle between wind-to and flight heading
            delta = math.radians(self.angle_diff(wind_to_deg, flight_heading))

            tailwind = wind_speed * math.cos(delta)  # + = tailwind
            crosswind = wind_speed * abs(math.sin(delta))  # always ≥ 0

            feats[f"{p}tailwind_ms"] = tailwind
            feats[f"{p}crosswind_ms"] = crosswind

            # Tailwind fraction: tailwind / total wind speed.
            # +1 = pure tailwind, −1 = pure headwind, 0 = pure crosswind.
            feats[f"{p}tailwind_fraction"] = self.safe_div(tailwind, wind_speed)

        else:
            feats[f"{p}tailwind_ms"] = NaN
            feats[f"{p}crosswind_ms"] = NaN
            feats[f"{p}tailwind_fraction"] = NaN

        # ── Derived: wind support = ground_speed − airspeed ──────────
        #
        # Positive  → bird benefits from wind (net tailwind along track)
        # Negative  → bird fights wind (net headwind)
        # Near zero → wind-neutral or pure crosswind
        #
        # This is season-invariant because it captures the bird's
        # experienced wind cost rather than the raw met state.
        # track.airspeed is the radar-estimated true airspeed (m/s).
        mean_gs = self._mean_ground_speed(track)
        if not math.isnan(mean_gs) and not math.isnan(track.airspeed):
            feats[f"{p}wind_support_ms"] = mean_gs - track.airspeed
            # Ratio: >1 means tailwind-boosted; <1 means headwind-slowed.
            feats[f"{p}gs_airspeed_ratio"] = self.safe_div(mean_gs, track.airspeed)
        else:
            feats[f"{p}wind_support_ms"] = NaN
            feats[f"{p}gs_airspeed_ratio"] = NaN

        # ── Derived: precipitation intensity flag ─────────────────────
        # Combine boolean flag (from Eelde) with precipitation amount to
        # give a 0/1/2 ordinal: 0=dry, 1=trace/light, 2=significant.
        if precip_mm is not None:
            if precip_mm == 0.0:
                feats[f"{p}precip_intensity"] = 0.0
            elif precip_mm < 1.0:
                feats[f"{p}precip_intensity"] = 1.0
            else:
                feats[f"{p}precip_intensity"] = 2.0
        else:
            feats[f"{p}precip_intensity"] = NaN

        # ── Derived: adverse conditions score ─────────────────────────
        # Unweighted sum of binary adverse-weather indicators.
        # High score → suppressed migration; useful as a single summary
        # feature in addition to the individual components.
        score = 0.0
        n_valid = 0
        for flag in (is_raining, is_fog, is_snow):
            if flag is not None:
                score += float(flag)
                n_valid += 1
        # Add low-visibility flag (code ≤ 20 ≈ visibility < ~1 km)
        if visibility is not None:
            score += 1.0 if visibility <= 20 else 0.0
            n_valid += 1
        feats[f"{p}adverse_score"] = score if n_valid > 0 else NaN

        # ── Derived: cloud cover fraction [0, 1] ─────────────────────
        # KNMI octants → fraction (8 octants = overcast = 1.0)
        if cloud_cover is not None:
            feats[f"{p}cloud_fraction"] = min(cloud_cover, 8.0) / 8.0
        else:
            feats[f"{p}cloud_fraction"] = NaN

        # ── Derived: thermal potential index ─────────────────────────
        # Proxy for convective (soaring) potential experienced by raptors.
        # High radiation + low cloud cover + warm temperature = good thermals.
        # Normalised to [0, ∞); values > 1 indicate strong thermal days.
        # Formula: radiation_jcm2 × (1 − cloud_fraction) / 200
        # (200 J/cm² is a typical peak clear-sky mid-day value)
        cloud_frac = feats.get(f"{p}cloud_fraction", NaN)
        if radiation is not None and not math.isnan(cloud_frac):
            feats[f"{p}thermal_potential"] = radiation * (1.0 - cloud_frac) / 200.0
        else:
            feats[f"{p}thermal_potential"] = NaN

        # ── Derived: air density proxy (kg/m³) ───────────────────────
        # ρ = P / (R_specific × T_kelvin)
        # where R_specific = 287.05 J/(kg·K) for dry air.
        # Denser air (cold, high pressure) generates more lift per unit
        # speed — birds can fly slower.  Thinner air (warm, low pressure)
        # requires higher airspeed to maintain lift.
        # This is a physics-grounded feature: the mechanism is aerodynamic
        # drag/lift, not "it's cold in December."
        # MUST pass adversarial validation — if it spikes, drop it.
        if temp_c is not None and pressure_hpa is not None:
            t_kelvin = temp_c + 273.15
            if t_kelvin > 0:
                feats[f"{p}air_density"] = (pressure_hpa * 100.0) / (287.05 * t_kelvin)
            else:
                feats[f"{p}air_density"] = NaN
        else:
            feats[f"{p}air_density"] = NaN

        # ── Hours from sunset (seasonally normalised time) ────────
        # Songbirds migrate nocturnally; encoding time relative to
        # sunset (not absolute hour) removes the seasonal shift in
        # sunset time.  A track 2 hours after sunset in September
        # and 2 hours after sunset in January represent the same
        # behavioural context even though absolute UTC hours differ.
        # Temporally robust by construction.
        if date_str is not None and hour is not None:
            sunset_h = _approx_sunset_hour_utc(date_str)
            if not math.isnan(sunset_h):
                # KNMI hour 1 = 00:30 UTC midpoint, hour 24 = 23:30 UTC
                track_hour_utc = hour - 0.5  # midpoint of KNMI hour bin
                feats[f"{p}hours_from_sunset"] = track_hour_utc - sunset_h
                # Circular encoding for models that struggle with wrap-around
                hrs_norm = (track_hour_utc - sunset_h) / 12.0 * math.pi
                feats[f"{p}sunset_sin"] = math.sin(hrs_norm)
                feats[f"{p}sunset_cos"] = math.cos(hrs_norm)
            else:
                feats[f"{p}hours_from_sunset"] = NaN
                feats[f"{p}sunset_sin"] = NaN
                feats[f"{p}sunset_cos"] = NaN
        else:
            feats[f"{p}hours_from_sunset"] = NaN
            feats[f"{p}sunset_sin"] = NaN
            feats[f"{p}sunset_cos"] = NaN
        
        # ── Derived: tidal state (from Rijkswaterstaat measurements) ──
        # Waders mass-flight to roost at high tide.  Water level and its
        # rate of change are direct proxies for tidal state.
        if self._tidal is not None and date_str is not None and hour is not None:
            try:
                _dt = datetime.strptime(
                    f"{date_str} {hour - 1:02d}:30:00", "%Y-%m-%d %H:%M:%S"
                )  # KNMI hour midpoint
                level = self._tidal.get_level(_dt)
                rate = self._tidal.get_rate(_dt)
                hrs_since_high = self._tidal.hours_since_high_tide(_dt)

                feats[f"{p}tide_level_cm"] = level if level is not None else NaN
                feats[f"{p}tide_rate_cmph"] = rate if rate is not None else NaN
                feats[f"{p}hours_since_high_tide"] = (
                    hrs_since_high if hrs_since_high is not None else NaN
                )

                # Tidal phase sin/cos from hours since high tide
                # Full tidal cycle ≈ 12.42 h
                if hrs_since_high is not None:
                    phase = hrs_since_high / 12.42 * 2.0 * math.pi
                    feats[f"{p}tide_sin"] = math.sin(phase)
                    feats[f"{p}tide_cos"] = math.cos(phase)
                else:
                    feats[f"{p}tide_sin"] = NaN
                    feats[f"{p}tide_cos"] = NaN
            except (ValueError, TypeError):
                feats[f"{p}tide_level_cm"] = NaN
                feats[f"{p}tide_rate_cmph"] = NaN
                feats[f"{p}hours_since_high_tide"] = NaN
                feats[f"{p}tide_sin"] = NaN
                feats[f"{p}tide_cos"] = NaN
        else:
            feats[f"{p}tide_level_cm"] = NaN
            feats[f"{p}tide_rate_cmph"] = NaN
            feats[f"{p}hours_since_high_tide"] = NaN
            feats[f"{p}tide_sin"] = NaN
            feats[f"{p}tide_cos"] = NaN

        return feats

    # ── Private helpers ───────────────────────────────────────────────

    @staticmethod
    def _parse_timestamp(ts: str) -> Tuple[Optional[str], Optional[int]]:
        """
        Parse a UTC timestamp string to (date_str, knmi_hour).

        KNMI hour convention: hour=1 covers 00:01–01:00 UTC.
        So a track starting at 00:35 UTC → hour=1.

        Accepts common ISO-8601 variants:
            "2023-09-15T21:34:00Z"
            "2023-09-15 21:34:00"
            "2023-09-15T21:34:00+00:00"
        """
        if not ts:
            return None, None
        # Normalise separators
        ts = ts.strip().replace(" ", "T")
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(ts)
        except ValueError:
            return None, None

        date_str = dt.strftime("%Y-%m-%d")
        # KNMI hour 1 = 00:xx–01:00; hour 24 = 23:xx–00:00 next day.
        knmi_hour = dt.hour + 1  # 0 → 1, 23 → 24

        return date_str, knmi_hour

    @staticmethod
    def _mean_heading(track: TrackData) -> float:
        """
        Mean track heading in degrees [0, 360) using circular mean of
        all per-segment bearings.

        Returns NaN if fewer than 2 points are available.
        """
        xs, ys = track.xs, track.ys
        n = len(xs)
        if n < 2:
            return NaN

        sin_sum = 0.0
        cos_sum = 0.0
        count = 0
        for i in range(n - 1):
            dx = xs[i + 1] - xs[i]
            dy = ys[i + 1] - ys[i]
            if dx == 0 and dy == 0:
                continue
            bearing = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
            sin_sum += math.sin(math.radians(bearing))
            cos_sum += math.cos(math.radians(bearing))
            count += 1

        if count == 0:
            return NaN

        mean_bearing = (math.degrees(math.atan2(sin_sum, cos_sum)) + 360.0) % 360.0
        return mean_bearing

    @staticmethod
    def _mean_ground_speed(track: TrackData) -> float:
        """Mean horizontal ground speed (m/s) from UTM coordinates."""
        xs, ys = track.xs, track.ys
        ts = track.times
        n = len(xs)
        if n < 2:
            return NaN

        speeds = []
        for i in range(n - 1):
            dt = ts[i + 1] - ts[i]
            if dt <= 0:
                continue
            dist = math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
            speeds.append(dist / dt)

        if not speeds:
            return NaN
        return sum(speeds) / len(speeds)

    @staticmethod
    def _fill_nans(p: str) -> Dict[str, float]:
        """
        Return all feature keys set to NaN.

        Called when the weather row cannot be found or the timestamp
        cannot be parsed.  Ensures a consistent column schema.
        """
        suffixes = [
            # raw scalars
            "wind_speed_ms",
            "wind_gust_ms",
            "wind_dir_deg",
            "wind_dir_sin",
            "wind_dir_cos",
            "temp_c",
            "dewpoint_c",
            "pressure_hpa",
            "visibility_code",
            "cloud_cover_octants",
            "rel_humidity_pct",
            "precip_mm",
            "precip_duration_h",
            "sunshine_h",
            "radiation_jcm2",
            "is_raining",
            "is_fog",
            "is_snow",
            # derived
            "dewpoint_depression_c",
            "tailwind_ms",
            "crosswind_ms",
            "tailwind_fraction",
            "wind_support_ms",
            "gs_airspeed_ratio",
            "precip_intensity",
            "adverse_score",
            "cloud_fraction",
            "thermal_potential",
            "air_density",
            # hours from sunset
            "hours_from_sunset",
            "sunset_sin",
            "sunset_cos",
            # tidal
            "tide_level_cm",
            "tide_rate_cmph",
            "hours_since_high_tide",
            "tide_sin",
            "tide_cos",
        ]
        return {f"{p}{s}": NaN for s in suffixes}


# ── Module-level utility ─────────────────────────────────────────────


def _f(val: Optional[float]) -> float:
    """Convert Optional[float] to float, mapping None → NaN."""
    return float(val) if val is not None else NaN


def _approx_sunset_hour_utc(date_str: str, latitude: float = 53.45) -> float:
    """
    Approximate sunset hour (UTC) for a given date and latitude.

    Uses the NOAA simplified sunrise/sunset equation.
    Accurate to ~15 minutes for mid-latitudes — sufficient for
    hourly binning.

    Parameters
    ----------
    date_str : "YYYY-MM-DD"
    latitude : degrees north (default: Eemshaven, NL = 53.45°N)

    Returns
    -------
    Sunset hour as a float in UTC (e.g. 19.5 = 19:30 UTC).
    Returns NaN on parse failure.
    """
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
    except (ValueError, TypeError):
        return NaN

    # Day of year
    doy = dt.timetuple().tm_yday

    # Solar declination (radians)
    decl = math.radians(23.45 * math.sin(math.radians(360 / 365 * (doy - 81))))
    lat_rad = math.radians(latitude)

    # Hour angle at sunset
    cos_ha = -math.tan(lat_rad) * math.tan(decl)
    # Clamp for polar regions (no sunset / no sunrise)
    if cos_ha > 1.0:
        return NaN  # no sunset (polar night)
    if cos_ha < -1.0:
        return 24.0  # midnight sun — return end of day
    ha = math.degrees(math.acos(cos_ha))

    # Solar noon ≈ 12:00 UTC for longitude ~6.8°E (Eemshaven).
    # Correction: solar_noon = 12.0 - longitude/15 ≈ 12.0 - 0.45 = 11.55
    solar_noon = 12.0 - 6.8 / 15.0
    sunset_utc = solar_noon + ha / 15.0

    return sunset_utc
