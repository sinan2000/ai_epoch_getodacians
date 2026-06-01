"""
kin.py — Kinematic features derived from 4D radar trajectories.

All spatial computations use UTM Zone 32N (EPSG:32632) coordinates
(track.xs, track.ys) so that distances are in metres and speeds in m/s
without angular distortion.  At Eemshaven (53.45°N), using raw degrees
would underestimate east-west distances by ~cos(53.45°) ≈ 40%.

The radar samples at 1 Hz (60 rpm), so consecutive (x, y, alt) triplets
separated by dt seconds give instantaneous ground-speed and climb-rate
estimates with ±0.5 s timing uncertainty.

Feature families:
    1. Ground speed statistics        — primary species separator
    2. Airspeed vs ground-speed delta — wind-support encoding
    3. Climb-rate statistics          — soaring / migration pattern
    4. Turn rate & heading variance   — raptor circling detector
    5. Trajectory shape               — straightness, sinuosity, convex hull
    6. Altitude features              — species-intrinsic height preferences
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple
from scipy.signal import welch as _scipy_welch
from . import BaseFeatureSet, TrackData

NaN = float("nan")


class KinematicsFeatures(BaseFeatureSet):

    @property
    def name(self) -> str:
        return "kin"

    def compute(self, track: TrackData) -> Dict[str, float]:
        p = "kin_"
        feats: Dict[str, float] = {}

        xs = track.xs
        ys = track.ys
        alts = track.alts
        ts = track.times
        n = len(xs)

        if n < 2:
            return self._fill_nans(p)

        # ── 0. Track metadata ────────────────────────────────────────
        feats[f"{p}duration_s"] = track.duration
        feats[f"{p}n_points"] = float(n)

        # ── Pre-compute per-segment quantities ────────────────────────
        # Each segment i connects point i → point i+1.
        # dt is the actual elapsed time between radar hits (should be ≈1 s
        # but may vary slightly; using real dt avoids fixed-rate assumptions).

        dts: List[float] = []  # elapsed time per segment (s)
        horiz_dists: List[float] = []  # horizontal displacement (m)
        ground_speeds: List[float] = []  # horizontal speed (m/s)
        climb_rates: List[float] = []  # signed vertical speed (m/s)
        bearings: List[float] = []  # heading of each segment (deg)

        for i in range(n - 1):
            dt = ts[i + 1] - ts[i]
            if dt <= 0:
                # Guard against duplicate timestamps or mis-ordered rows.
                continue

            dx = xs[i + 1] - xs[i]
            dy = ys[i + 1] - ys[i]
            dz = alts[i + 1] - alts[i]

            hdist = math.hypot(dx, dy)  # horizontal Euclidean distance (m)

            dts.append(dt)
            horiz_dists.append(hdist)
            ground_speeds.append(hdist / dt)
            climb_rates.append(dz / dt)
            bearings.append(self.bearing_deg(xs[i], ys[i], xs[i + 1], ys[i + 1]))

        ns = len(ground_speeds)  # number of valid segments
        if ns == 0:
            return self._fill_nans(p)

        # ── 1. Ground speed statistics (m/s) ─────────────────────────
        # Ducks/pigeons: 18–24 m/s; geese/cormorants: 15–20 m/s;
        # gulls: 10–15 m/s; raptors/songbirds: 8–14 m/s.
        feats[f"{p}gs_mean"] = sum(ground_speeds) / ns
        feats[f"{p}gs_std"] = _pstdev(ground_speeds)
        feats[f"{p}gs_max"] = max(ground_speeds)
        feats[f"{p}gs_median"] = _percentile(sorted(ground_speeds), 50)
        feats[f"{p}gs_p05"] = _percentile(sorted(ground_speeds), 5)
        feats[f"{p}gs_p95"] = _percentile(sorted(ground_speeds), 95)
        feats[f"{p}gs_iqr"] = feats[f"{p}gs_p95"] - feats[f"{p}gs_p05"]

        # ── 1b. 3D speed (horizontal + vertical) ─────────────────────
        # For steep-climbing raptors or diving birds, 3D speed differs
        # meaningfully from ground speed alone.
        speeds_3d = [math.hypot(gs, cr) for gs, cr in zip(ground_speeds, climb_rates)]
        feats[f"{p}speed_3d_mean"] = sum(speeds_3d) / ns
        feats[f"{p}speed_3d_std"] = _pstdev(speeds_3d)

        # ── 2. Airspeed vs ground-speed differential ──────────────────
        # track.airspeed is the radar-derived average airspeed (m/s).
        # Positive delta → tailwind support; negative → headwind.
        # This ratio is more robust to seasonal weather than either alone.
        mean_gs = feats[f"{p}gs_mean"]
        feats[f"{p}airspeed_raw"] = track.airspeed
        feats[f"{p}airspeed_delta"] = track.airspeed - mean_gs
        feats[f"{p}airspeed_ratio"] = self.safe_div(track.airspeed, mean_gs)

        # ── 3. Climb-rate statistics (m/s) ───────────────────────────
        # Positive = ascending, negative = descending.
        # Raptors: sustained positive climb (thermal) then long glide.
        # Migrating birds: near-zero mean, low variance.
        # Clutter: effectively zero throughout.
        pos_climbs = [v for v in climb_rates if v > 0]
        neg_climbs = [v for v in climb_rates if v < 0]

        feats[f"{p}climb_mean"] = sum(climb_rates) / ns
        feats[f"{p}climb_std"] = _pstdev(climb_rates)
        feats[f"{p}climb_max"] = max(climb_rates)  # max ascent
        feats[f"{p}climb_min"] = min(climb_rates)  # max descent
        feats[f"{p}climb_abs_mean"] = sum(abs(v) for v in climb_rates) / ns

        # ── Climb rate kurtosis ───────────────────────────────────
        # Heavy-tailed (leptokurtic) for bounding songbirds that
        # alternate between powered climb and passive descent.
        # Platykurtic (flat) for large birds with steady climb rates.
        # Temporally robust: reflects wingbeat/flight-mode physics.
        feats[f"{p}climb_kurtosis"] = _kurtosis(climb_rates)
        feats[f"{p}climb_skewness"] = _skewness(climb_rates)

        # Fraction of segments that are ascending vs descending
        feats[f"{p}frac_ascending"] = len(pos_climbs) / ns
        feats[f"{p}frac_descending"] = len(neg_climbs) / ns

        # Ratio of climbing to descending segments
        feats[f"{p}climb_segment_ratio"] = self.safe_div(
            float(len(pos_climbs)), float(len(neg_climbs))
        )

        # Ratio of mean ascent rate to mean descent rate magnitude.
        # Raptors have high ascent / low descent (thermal glide cycle).
        mean_asc = (sum(pos_climbs) / len(pos_climbs)) if pos_climbs else 0.0
        mean_desc = (
            sum(abs(v) for v in neg_climbs) / len(neg_climbs) if neg_climbs else 0.0
        )
        feats[f"{p}climb_asc_desc_ratio"] = self.safe_div(mean_asc, mean_desc)

        # ── 3b. Climb streaks (raptor staircase detection) ───────────
        # Max consecutive ascending/descending segments.  Raptors show
        # long ascending streaks (thermal) then long descending (glide).
        asc_flags = [1 if v > 0 else 0 for v in climb_rates]
        feats[f"{p}climb_streak_asc_max"] = float(_max_run(asc_flags, 1))
        feats[f"{p}climb_streak_desc_max"] = float(_max_run(asc_flags, 0))
        feats[f"{p}climb_streak_asc_mean"] = _mean_run(asc_flags, 1)
        feats[f"{p}climb_streak_desc_mean"] = _mean_run(asc_flags, 0)

        # ── 4. Turn rate and heading variance ────────────────────────
        # Turn rate = magnitude of bearing change per second (deg/s).
        # High mean turn rate + high variance → circling (raptor thermals).
        # Low mean turn rate → straight migratory flight (geese, ducks).
        if len(bearings) >= 2:
            turn_rates: List[float] = []
            for i in range(len(bearings) - 1):
                # Time elapsed between the middle of segment i and segment i+1
                dt_next = dts[i + 1] if i + 1 < len(dts) else dts[i]
                dt = (dts[i] + dt_next) / 2.0
                angle_change = abs(self.angle_diff(bearings[i], bearings[i + 1]))
                turn_rates.append(angle_change / dt if dt > 0 else NaN)

            valid_tr = [v for v in turn_rates if not math.isnan(v)]
            if valid_tr:
                feats[f"{p}turn_rate_mean"] = sum(valid_tr) / len(valid_tr)
                feats[f"{p}turn_rate_std"] = _pstdev(valid_tr)
                feats[f"{p}turn_rate_max"] = max(valid_tr)
                # Fraction of segments with sharp turns (>30°/s and >15°/s).
                # High fraction → circling raptors or foraging gulls.
                feats[f"{p}frac_turns_gt30"] = sum(
                    1 for v in valid_tr if v > 30.0
                ) / len(valid_tr)
                feats[f"{p}frac_turns_gt15"] = sum(
                    1 for v in valid_tr if v > 15.0
                ) / len(valid_tr)
            else:
                feats[f"{p}turn_rate_mean"] = NaN
                feats[f"{p}turn_rate_std"] = NaN
                feats[f"{p}turn_rate_max"] = NaN
                feats[f"{p}frac_turns_gt30"] = NaN
                feats[f"{p}frac_turns_gt15"] = NaN

            # Heading variance: circular standard deviation.
            # Low → directed flight; high → circling / opportunistic.
            feats[f"{p}heading_circ_std"] = _circular_std(bearings)

            # ── Turn rate entropy ─────────────────────────────────────
            # Shannon entropy of the heading-change distribution.
            # Raptors produce periodic heading changes during thermal
            # circling → distinctive peaked entropy.
            # Gulls show high entropy but more uniform randomness.
            # Direct fliers (geese, pigeons) → low entropy (narrow
            # distribution around zero).
            # Temporally robust: encodes flight mode geometry, not
            # environmental conditions.
            if valid_tr and len(valid_tr) >= 3:
                feats[f"{p}turn_rate_entropy"] = _histogram_entropy(valid_tr, n_bins=12)
            else:
                feats[f"{p}turn_rate_entropy"] = NaN
        else:
            feats[f"{p}turn_rate_mean"] = NaN
            feats[f"{p}turn_rate_std"] = NaN
            feats[f"{p}turn_rate_max"] = NaN
            feats[f"{p}heading_circ_std"] = NaN
            feats[f"{p}turn_rate_entropy"] = NaN
            feats[f"{p}frac_turns_gt30"] = NaN
            feats[f"{p}frac_turns_gt15"] = NaN

        # ── 5. Trajectory shape features ─────────────────────────────

        # Straightness index = net displacement / total path length.
        # Range [0, 1]; values > 0.9 → directed migration (geese, ducks);
        # values < 0.3 → circling (raptors).
        # Reference: Batschelet (1981); Benhamou (2004) cautions against
        # fractal dimension for short tracks — we omit it in favour of
        # straightness and sinuosity which are well-behaved for n ≥ 3.
        total_dist = sum(horiz_dists)
        net_disp = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        feats[f"{p}straightness"] = self.safe_div(net_disp, total_dist)
        feats[f"{p}total_dist_m"] = total_dist
        feats[f"{p}net_disp_m"] = net_disp

        # Sinuosity: path length divided by the straight-line distance
        # between endpoints.  Inverse of straightness; > 1 always.
        # High sinuosity → tortuous path (gulls, raptors).
        feats[f"{p}sinuosity"] = self.safe_div(total_dist, net_disp)

        # Convex hull area (2-D, horizontal plane).
        # Raptors circling over a thermal have large hull area relative to
        # total path length.  Straight migrants have near-zero hull area.
        hull_area = _convex_hull_area(list(zip(xs, ys)))
        feats[f"{p}hull_area_m2"] = hull_area
        # Normalised by total distance squared → scale-independent shape.
        feats[f"{p}hull_area_normed"] = self.safe_div(hull_area, total_dist**2)

        # Mean step length and its coefficient of variation.
        # Flocks and soaring birds show higher CV (irregular step lengths).
        mean_step = total_dist / ns
        feats[f"{p}step_mean_m"] = mean_step
        feats[f"{p}step_cv"] = self.safe_div(_pstdev(horiz_dists), mean_step)

        # ── 5e. Mean track heading (circular-encoded) ────────────────
        # Migration direction prior: SW in autumn, NE in spring at
        # Eemshaven.  Sin/cos encoding avoids the 0°/360° discontinuity.
        if bearings:
            sin_sum = sum(math.sin(math.radians(b)) for b in bearings)
            cos_sum = sum(math.cos(math.radians(b)) for b in bearings)
            mean_hdg = (math.degrees(math.atan2(sin_sum, cos_sum)) + 360.0) % 360.0
            feats[f"{p}heading_mean_sin"] = math.sin(math.radians(mean_hdg))
            feats[f"{p}heading_mean_cos"] = math.cos(math.radians(mean_hdg))
        else:
            feats[f"{p}heading_mean_sin"] = NaN
            feats[f"{p}heading_mean_cos"] = NaN

        # ── 5b. Katz Fractal Dimension ───────────────────────────────
        # KFD = log(n) / (log(n) + log(d / L))
        # where n = number of steps, L = total path length,
        # d = max displacement from first point to any other point.
        # High KFD → complex space-filling path (raptors, foraging waders).
        # Low KFD  → linear transit (geese, ducks, pigeons).
        # Robust to track length and wind — purely geometric.
        max_disp = 0.0
        for i in range(1, n):
            d = math.hypot(xs[i] - xs[0], ys[i] - ys[0])
            if d > max_disp:
                max_disp = d
        if ns > 1 and total_dist > 0 and max_disp > 0:
            log_n = math.log(ns)
            feats[f"{p}katz_fd"] = log_n / (log_n + math.log(max_disp / total_dist))
        else:
            feats[f"{p}katz_fd"] = NaN

        # ── 5c. Ground speed coefficient of variation ─────────────────
        # CV = std / mean.  Low → steady transit (geese, ducks, pigeons).
        # High → erratic speed changes (raptors hunting, waders foraging).
        # Tree models *can* learn std/mean implicitly, but providing it
        # directly helps on minority classes with few samples.
        feats[f"{p}gs_cv"] = self.safe_div(feats[f"{p}gs_std"], feats[f"{p}gs_mean"])

        # ── Speed autocorrelation at lag-1 ────────────────────────
        # Measures flight smoothness / speed consistency.
        # High autocorrelation → steady cruise (geese, ducks, pigeons).
        # Low autocorrelation → erratic speed (raptors, foraging gulls).
        # Temporally robust: determined by flight mode, not weather.
        if ns >= 3:
            feats[f"{p}gs_autocorr_lag1"] = _autocorr(ground_speeds, 1)
        else:
            feats[f"{p}gs_autocorr_lag1"] = NaN

        # ── 5d. Acceleration statistics ───────────────────────────────
        # Second derivative of position — captures jerk / sudden maneuvers.
        # Raptors: high max acceleration (diving), high std (alternating).
        # Songbirds: bounding flight → periodic acceleration spikes.
        # Geese/ducks: low, steady acceleration (cruise).
        if ns >= 2:
            accels: List[float] = []
            for i in range(1, ns):
                dt = dts[i] if i < len(dts) else dts[-1]
                if dt > 0:
                    accels.append((ground_speeds[i] - ground_speeds[i - 1]) / dt)
            if accels:
                abs_accels = [abs(a) for a in accels]
                feats[f"{p}accel_mean"] = sum(abs_accels) / len(abs_accels)
                feats[f"{p}accel_std"] = _pstdev(abs_accels)
                feats[f"{p}accel_max"] = max(abs_accels)
            else:
                feats[f"{p}accel_mean"] = NaN
                feats[f"{p}accel_std"] = NaN
                feats[f"{p}accel_max"] = NaN
        else:
            feats[f"{p}accel_mean"] = NaN
            feats[f"{p}accel_std"] = NaN
            feats[f"{p}accel_max"] = NaN

        # ── 6. Altitude features ─────────────────────────────────────
        # Use track.alts (metres above radar height) directly.
        # Also include the CSV-supplied min_z / max_z as they are
        # computed by the radar firmware over the full track.
        mean_alt = sum(alts) / n
        feats[f"{p}alt_mean"] = mean_alt
        feats[f"{p}alt_std"] = _pstdev(alts)
        feats[f"{p}alt_min"] = min(alts)
        feats[f"{p}alt_max"] = max(alts)
        feats[f"{p}alt_range"] = max(alts) - min(alts)

        # Radar-supplied min/max altitude (may differ slightly from parsed
        # trajectory alts due to firmware smoothing).
        feats[f"{p}min_z"] = track.min_z
        feats[f"{p}max_z"] = track.max_z
        feats[f"{p}z_range"] = track.max_z - track.min_z

        # Altitude trend: positive slope → gaining height (thermal entry);
        # negative → descending (approach / glide-out).
        feats[f"{p}alt_slope"] = self.linear_slope(ts, alts)

        # Fraction of track spent above 500 m — separates high-altitude
        # migrants (geese, waders) from low-flying ducks and clutter.
        feats[f"{p}frac_above_500m"] = sum(1 for a in alts if a > 500) / n
        feats[f"{p}frac_above_200m"] = sum(1 for a in alts if a > 200) / n

        # ── 6b. Altitude spectral features (bounding detection) ──────
        # Songbird bounding flight creates 1–5 m altitude oscillations
        # with period 0.5–2 s.  Welch PSD on detrended altitude captures
        # this periodicity even at 1 Hz sampling.
        feats.update(self._altitude_spectral(ts, alts, p))

        # ── 6c. Speed spectral features (flap-glide modulation) ──────
        # Flap-glide birds show periodic speed oscillations at 5–30 s.
        feats.update(self._speed_spectral(dts, ground_speeds, p))

        # ── Within-track z-scored features ────────────────────────
        # Z-scoring within a single track removes absolute-value shifts
        # caused by calibration, season, or atmospheric conditions.
        # The z-scored versions capture temporal *pattern* rather than
        # absolute level — e.g. "speed accelerated then decelerated"
        # rather than "speed was 18 m/s".
        # Both raw and z-scored versions are kept; tree models can
        # exploit different aspects of each.
        feats[f"{p}gs_zscore_std"] = self.safe_div(
            feats[f"{p}gs_std"], feats[f"{p}gs_mean"]
        )  # same as CV but explicit z-score framing
        feats[f"{p}alt_zscore_range"] = (
            self.safe_div(feats[f"{p}alt_range"], feats[f"{p}alt_std"])
            if feats[f"{p}alt_std"] > 0
            else NaN
        )
        feats[f"{p}climb_zscore_range"] = (
            self.safe_div(
                feats[f"{p}climb_max"] - feats[f"{p}climb_min"],
                feats[f"{p}climb_std"],
            )
            if feats[f"{p}climb_std"] > 0
            else NaN
        )

        # Step regularity: step_cv already exists, but add step length
        # normalized by mean ground speed × mean dt — removes wind scaling
        mean_dt = sum(dts) / len(dts) if dts else 1.0
        expected_step = feats[f"{p}gs_mean"] * mean_dt
        feats[f"{p}step_norm"] = self.safe_div(feats[f"{p}step_mean_m"], expected_step)

        # Altitude relative to track range — where in its own altitude
        # band does the bird spend most time? Removes absolute altitude shift.
        if feats[f"{p}z_range"] > 0:
            feats[f"{p}alt_rel_position"] = self.safe_div(
                feats[f"{p}alt_mean"] - feats[f"{p}min_z"], feats[f"{p}z_range"]
            )
        else:
            feats[f"{p}alt_rel_position"] = 0.5  # centered if no range

        # Min altitude as fraction of mean altitude — captures "how low
        # does it go relative to its cruising height"
        feats[f"{p}min_z_rel"] = self.safe_div(
            feats[f"{p}min_z"], feats[f"{p}alt_mean"]
        )

        # ── 6d. Spatial position ──────────────────────────────────────
        # Mean lat/lon lets the model learn site-specific priors
        # (e.g. cormorant commuting corridors, wader tidal flats).
        if track.lats and track.lons:
            feats[f"{p}mean_lat"] = sum(track.lats) / len(track.lats)
            feats[f"{p}mean_lon"] = sum(track.lons) / len(track.lons)
        else:
            feats[f"{p}mean_lat"] = NaN
            feats[f"{p}mean_lon"] = NaN

        # Ground speed range normalized by mean — captures speed variability
        # independent of absolute speed level
        gs_range = feats[f"{p}gs_p95"] - feats[f"{p}gs_p05"]
        feats[f"{p}gs_range_norm"] = self.safe_div(gs_range, feats[f"{p}gs_mean"])

        return feats

    # ── Private fill-NaN ─────────────────────────────────────────────

    @staticmethod
    def _speed_spectral(
        dts: List[float], speeds: List[float], p: str
    ) -> Dict[str, float]:
        """Welch PSD features on detrended ground-speed time-series."""
        out: Dict[str, float] = {
            f"{p}gs_dominant_freq": NaN,
            f"{p}gs_spectral_entropy": NaN,
        }
        n = len(speeds)
        if n < 8:
            return out

        ts_approx = [0.0]
        for dt in dts:
            ts_approx.append(ts_approx[-1] + dt)
        ts_approx = ts_approx[:n]  # align with speeds

        slope = BaseFeatureSet.linear_slope(ts_approx, speeds)
        intercept = (sum(speeds) / n) - slope * (sum(ts_approx) / n)
        detrended = [s - (slope * t + intercept) for t, s in zip(ts_approx, speeds)]

        nperseg = min(n, max(4, n // 2))
        freqs, psd = _scipy_welch(detrended, fs=1.0, nperseg=nperseg)

        freqs, psd = freqs[1:], psd[1:]
        if len(psd) == 0 or sum(psd) == 0:
            return out

        total_power = sum(psd)
        norm_psd = [s / total_power for s in psd]

        peak_idx = max(range(len(psd)), key=lambda i: psd[i])
        out[f"{p}gs_dominant_freq"] = float(freqs[peak_idx])

        entropy = 0.0
        for s in norm_psd:
            if s > 0:
                entropy -= s * math.log(s)
        out[f"{p}gs_spectral_entropy"] = entropy

        return out

    @staticmethod
    def _altitude_spectral(
        ts: List[float], alts: List[float], p: str
    ) -> Dict[str, float]:
        """Welch PSD features on detrended altitude time-series."""
        out: Dict[str, float] = {
            f"{p}alt_dominant_freq": NaN,
            f"{p}alt_spectral_entropy": NaN,
        }
        n = len(alts)
        if n < 8:
            return out

        # Detrend: subtract linear fit
        slope = BaseFeatureSet.linear_slope(ts, alts)
        intercept = (sum(alts) / n) - slope * (sum(ts) / n)
        detrended = [a - (slope * t + intercept) for t, a in zip(ts, alts)]

        nperseg = min(n, max(4, n // 2))
        freqs, psd = _scipy_welch(detrended, fs=1.0, nperseg=nperseg)

        # Exclude DC
        freqs, psd = freqs[1:], psd[1:]
        if len(psd) == 0 or sum(psd) == 0:
            return out

        total_power = sum(psd)
        norm_psd = [s / total_power for s in psd]

        # Dominant frequency
        peak_idx = max(range(len(psd)), key=lambda i: psd[i])
        out[f"{p}alt_dominant_freq"] = float(freqs[peak_idx])

        # Spectral entropy
        entropy = 0.0
        for s in norm_psd:
            if s > 0:
                entropy -= s * math.log(s)
        out[f"{p}alt_spectral_entropy"] = entropy

        return out

    @staticmethod
    def _fill_nans(p: str) -> Dict[str, float]:
        """Return all feature keys set to NaN for tracks too short to process."""
        suffixes = [
            # ground speed
            "gs_mean",
            "gs_std",
            "gs_max",
            "gs_median",
            "gs_p05",
            "gs_p95",
            "gs_iqr",
            # airspeed
            "airspeed_raw",
            "airspeed_delta",
            "airspeed_ratio",
            # climb rate
            "climb_mean",
            "climb_std",
            "climb_max",
            "climb_min",
            "climb_abs_mean",
            "frac_ascending",
            "frac_descending",
            "climb_segment_ratio",
            "climb_asc_desc_ratio",
            # turn rate / heading
            "turn_rate_mean",
            "turn_rate_std",
            "turn_rate_max",
            "heading_circ_std",
            # shape
            "straightness",
            "total_dist_m",
            "net_disp_m",
            "sinuosity",
            "hull_area_m2",
            "hull_area_normed",
            "step_mean_m",
            "step_cv",
            "katz_fd",
            "gs_cv",
            "accel_mean",
            "accel_std",
            "accel_max",
            # turn rate entropy
            "turn_rate_entropy",
            # climb rate higher moments
            "climb_kurtosis",
            "climb_skewness",
            # speed autocorrelation
            "gs_autocorr_lag1",
            # within-track z-scored
            "gs_zscore_std",
            "alt_zscore_range",
            "climb_zscore_range",
            # altitude
            "alt_mean",
            "alt_std",
            "alt_min",
            "alt_max",
            "alt_range",
            "min_z",
            "max_z",
            "z_range",
            "alt_slope",
            "frac_above_500m",
            "frac_above_200m",
            "gs_range_norm",
            "min_z_rel",
            "alt_rel_position",
            "step_norm",
            # track metadata
            "duration_s",
            "n_points",
            # 3D speed
            "speed_3d_mean",
            "speed_3d_std",
            # sharp turn fractions
            "frac_turns_gt30",
            "frac_turns_gt15",
            # mean heading
            "heading_mean_sin",
            "heading_mean_cos",
            # climb streaks
            "climb_streak_asc_max",
            "climb_streak_desc_max",
            "climb_streak_asc_mean",
            "climb_streak_desc_mean",
            # altitude spectral
            "alt_dominant_freq",
            "alt_spectral_entropy",
            # speed spectral
            "gs_dominant_freq",
            "gs_spectral_entropy",
            # spatial
            "mean_lat",
            "mean_lon",
        ]
        return {f"{p}{s}": NaN for s in suffixes}


# ── Module-level pure math helpers ───────────────────────────────────
# Defined at module level (not as class methods) because they are generic
# numerical routines with no dependency on TrackData or BaseFeatureSet.


def _pstdev(values: List[float]) -> float:
    """Population standard deviation.  Returns 0.0 for single-element lists."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / n)


def _percentile(sorted_vals: List[float], pct: float) -> float:
    """Linear-interpolation percentile on a pre-sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return NaN
    if n == 1:
        return sorted_vals[0]
    idx = (pct / 100) * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _circular_std(bearings_deg: List[float]) -> float:
    """
    Circular standard deviation of a list of bearings (degrees).

    Uses the standard directional statistics formula:
        R = |mean of unit vectors|
        circ_std = sqrt(-2 * ln(R))   (radians, converted to degrees)

    Returns 0.0 for a single bearing, 180/sqrt(2) ≈ 127° for uniform
    distribution (maximum disorder).
    """
    n = len(bearings_deg)
    if n < 2:
        return 0.0
    sin_sum = sum(math.sin(math.radians(b)) for b in bearings_deg)
    cos_sum = sum(math.cos(math.radians(b)) for b in bearings_deg)
    R = math.hypot(sin_sum, cos_sum) / n  # mean resultant length [0, 1]
    if R <= 1e-12:
        return NaN  # Uniform distribution; math.log(0) is undefined
    if R >= 1.0:
        return 0.0
    return math.degrees(math.sqrt(-2.0 * math.log(R)))


def _convex_hull_area(points: List[Tuple[float, float]]) -> float:
    """
    Area of the 2-D convex hull via the shoelace formula on the
    Graham-scan hull.

    Returns 0.0 for collinear or degenerate point sets (< 3 unique points).
    Complexity: O(n log n).
    """
    # Deduplicate
    pts = list({(round(x, 3), round(y, 3)) for x, y in points})
    if len(pts) < 3:
        return 0.0

    # Graham scan
    pts.sort(key=lambda p: (p[1], p[0]))  # anchor = lowest-leftmost
    anchor = pts[0]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def angle_key(p):
        dx, dy = p[0] - anchor[0], p[1] - anchor[1]
        # Sort by angle first, then by squared distance to anchor
        return (math.atan2(dy, dx), dx * dx + dy * dy)

    rest = sorted(pts[1:], key=angle_key)
    hull = [anchor]
    for p in rest:
        while len(hull) >= 2 and cross(hull[-2], hull[-1], p) <= 0:
            hull.pop()
        hull.append(p)

    if len(hull) < 3:
        return 0.0

    # Shoelace formula
    area = 0.0
    h = len(hull)
    for i in range(h):
        j = (i + 1) % h
        area += hull[i][0] * hull[j][1]
        area -= hull[j][0] * hull[i][1]
    return abs(area) / 2.0


def _skewness(values: List[float]) -> float:
    """Population skewness (Fisher). NaN if std == 0 or n < 3."""
    n = len(values)
    if n < 3:
        return NaN
    mean = sum(values) / n
    m2 = sum((v - mean) ** 2 for v in values) / n
    m3 = sum((v - mean) ** 3 for v in values) / n
    if m2 == 0:
        return NaN
    return m3 / (m2**1.5)


def _kurtosis(values: List[float]) -> float:
    """Excess kurtosis (Fisher, normal = 0). NaN if std == 0 or n < 4."""
    n = len(values)
    if n < 4:
        return NaN
    mean = sum(values) / n
    m2 = sum((v - mean) ** 2 for v in values) / n
    m4 = sum((v - mean) ** 4 for v in values) / n
    if m2 == 0:
        return NaN
    return m4 / (m2**2) - 3.0


def _autocorr(values: List[float], lag: int) -> float:
    """Normalised autocorrelation at given lag. Returns NaN if n <= lag or var == 0."""
    n = len(values)
    if n <= lag + 1:
        return NaN
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values)
    if var == 0:
        return NaN
    cov = sum((values[i] - mean) * (values[i + lag] - mean) for i in range(n - lag))
    return cov / var


def _histogram_entropy(values: List[float], n_bins: int = 12) -> float:
    """
    Shannon entropy of a histogram of values.

    Uses the 5th-95th percentile range to avoid outlier-dominated bins.
    Returns NaN if fewer than 3 values or zero range.
    """
    n = len(values)
    if n < 3:
        return NaN
    sorted_v = sorted(values)
    lo = sorted_v[max(0, int(0.05 * n))]
    hi = sorted_v[min(n - 1, int(0.95 * n))]
    if hi <= lo:
        return NaN
    bin_width = (hi - lo) / n_bins
    counts = [0] * n_bins
    for v in values:
        idx = int((v - lo) / bin_width)
        idx = max(0, min(n_bins - 1, idx))
        counts[idx] += 1
    total = sum(counts)
    if total == 0:
        return NaN
    entropy = 0.0
    for c in counts:
        if c > 0:
            prob = c / total
            entropy -= prob * math.log(prob)
    return entropy


def _max_run(flags: List[int], target: int) -> int:
    """Length of the longest consecutive run of *target* in *flags*."""
    best = cur = 0
    for f in flags:
        if f == target:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _mean_run(flags: List[int], target: int) -> float:
    """Mean length of all runs of *target* in *flags*.  0.0 if none."""
    runs: List[int] = []
    cur = 0
    for f in flags:
        if f == target:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return float(sum(runs) / len(runs)) if runs else 0.0
