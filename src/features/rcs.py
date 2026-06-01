"""
rcs.py — Radar Cross Section (RCS) features.

The Robin Radar MAX samples at 1 Hz (60 rpm).  True wing-beat frequencies
(3–20 Hz) are above the Nyquist limit, so individual beats cannot be
resolved.  What we *can* extract:

  1. Amplitude statistics in both dB and linear (m²) domains — the primary
     bird-size discriminator.
  2. Modulation / variability features — capture wing-beat-induced RCS
     fluctuation amplitude, which varies systematically by species.
  3. Temporal / spectral structure — autocorrelation, spectral entropy, and
     dominant low-frequency components encode flight mode (continuous
     flapping vs. flap-glide vs. soaring) even at 1 Hz.
  4. Streak / run-length features — periods above/below mean RCS reflect
     intermittent soaring (raptors) or bounding flight (songbirds).

Important: mean and variance are computed in *linear* scale (m²) before any
dB conversion.  Averaging in dB is mathematically incorrect and biases
results toward larger targets.  Conversion: rcs_m2 = 10 ** (rcs_dB / 10).
Both representations are kept as separate features because tree-based models
can exploit different aspects of each.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, List

from . import BaseFeatureSet, TrackData

NaN = float("nan")

# Welch PSD is optional — scipy may not be available in all envs.
try:
    from scipy.signal import welch as _scipy_welch

    _SCIPY_OK = True
except ImportError:
    _SCIPY_OK = False


class RcsFeatures(BaseFeatureSet):

    @property
    def name(self) -> str:
        return "rcs"

    def compute(self, track: TrackData) -> Dict[str, float]:
        p = "rcs_"
        feats: Dict[str, float] = {}
        rcss = track.rcss
        n = len(rcss)

        if n < 2:
            return self._fill_nans(p)

        # ── Convert to linear scale (m²) ─────────────────────────────
        # rcs_dBm² → m²:  linear = 10^(dB/10)
        # Required for mathematically correct mean / variance.
        lin = [10.0 ** (v / 10.0) for v in rcss]

        # ── 1. dB-domain amplitude statistics ────────────────────────
        feats[f"{p}db_mean"] = sum(rcss) / n
        feats[f"{p}db_std"] = statistics.pstdev(rcss)
        feats[f"{p}db_min"] = min(rcss)
        feats[f"{p}db_max"] = max(rcss)
        feats[f"{p}db_range"] = feats[f"{p}db_max"] - feats[f"{p}db_min"]

        sorted_db = sorted(rcss)
        feats[f"{p}db_p05"] = self._percentile(sorted_db, 5)
        feats[f"{p}db_p25"] = self._percentile(sorted_db, 25)
        feats[f"{p}db_median"] = self._percentile(sorted_db, 50)
        feats[f"{p}db_p75"] = self._percentile(sorted_db, 75)
        feats[f"{p}db_p95"] = self._percentile(sorted_db, 95)
        feats[f"{p}db_iqr"] = feats[f"{p}db_p75"] - feats[f"{p}db_p25"]
        feats[f"{p}db_p5_p95_range"] = feats[f"{p}db_p95"] - feats[f"{p}db_p05"]

        # Higher-order moments in dB domain
        feats[f"{p}db_skewness"] = self._skewness(rcss)
        feats[f"{p}db_kurtosis"] = self._kurtosis(rcss)

        # ── 2. Linear-domain amplitude statistics ────────────────────
        # Mean in linear is the physically correct size estimator.
        lin_mean = sum(lin) / n
        feats[f"{p}lin_mean"] = lin_mean
        feats[f"{p}lin_std"] = math.sqrt(sum((v - lin_mean) ** 2 for v in lin) / n)

        sorted_lin = sorted(lin)
        feats[f"{p}lin_median"] = self._percentile(sorted_lin, 50)
        feats[f"{p}lin_p05"] = self._percentile(sorted_lin, 5)
        feats[f"{p}lin_p95"] = self._percentile(sorted_lin, 95)
        feats[f"{p}lin_iqr"] = self._percentile(sorted_lin, 75) - self._percentile(
            sorted_lin, 25
        )

        # Mean in dB computed *from* linear mean — the correct back-conversion.
        feats[f"{p}lin_mean_db"] = 10.0 * math.log10(lin_mean) if lin_mean > 0 else NaN

        # Higher-order moments in linear domain
        feats[f"{p}lin_skewness"] = self._skewness(lin)
        feats[f"{p}lin_kurtosis"] = self._kurtosis(lin)

        # Coefficient of variation in linear — normalised modulation depth.
        # High CV → strong wing-beat modulation (songbirds, waders).
        # Low CV  → steady RCS (large soaring birds, clutter).
        feats[f"{p}lin_cv"] = self.safe_div(feats[f"{p}lin_std"], lin_mean)

        # ── Log(linear RCS) range ─────────────────────────────────
        # log(RCS) range within track reflects wingbeat amplitude ×
        # body geometry.  More robust than dB range because it
        # operates on the physically meaningful linear scale before
        # log-compressing.  Species-intrinsic: determined by wing
        # area and aspect ratio, not by environment.
        log_lin = [math.log(v) if v > 0 else NaN for v in lin]
        valid_log_lin = [v for v in log_lin if not math.isnan(v)]
        if len(valid_log_lin) >= 2:
            feats[f"{p}log_lin_range"] = max(valid_log_lin) - min(valid_log_lin)
            feats[f"{p}log_lin_std"] = _log_lin_std(valid_log_lin)
        else:
            feats[f"{p}log_lin_range"] = NaN
            feats[f"{p}log_lin_std"] = NaN

        # ── 3. Temporal / autocorrelation structure ───────────────────
        # Lags 1–3: second-to-second RCS consistency.
        # Lags 5–20: flap-glide periodicity (raptors cycle every 7–35 s).
        for lag in (1, 2, 3, 5, 10, 15, 20):
            feats[f"{p}autocorr_lag{lag}"] = self._autocorr(rcss, lag)

        # Peak autocorrelation lag in the 5–30 range — directly encodes
        # the flap-glide cycle period.  NaN if track is too short.
        if n > 30:
            best_lag, best_ac = 5, -2.0
            for lag in range(5, min(31, n - 1)):
                ac = self._autocorr(rcss, lag)
                if not math.isnan(ac) and ac > best_ac:
                    best_ac = ac
                    best_lag = lag
            feats[f"{p}peak_autocorr_lag"] = float(best_lag)
            feats[f"{p}peak_autocorr_val"] = best_ac
        else:
            feats[f"{p}peak_autocorr_lag"] = NaN
            feats[f"{p}peak_autocorr_val"] = NaN

        # ── 4. Spectral features (Welch PSD on detrended dB series) ──
        # scipy.signal.welch gives a more stable PSD than a raw FFT for
        # short, noisy tracks.  We extract:
        #   • dominant_freq  — frequency of peak power (Hz)
        #   • spectral_entropy — flatness of the PSD; high entropy means
        #     no dominant periodicity (soaring / clutter); low entropy
        #     means a clear periodic modulation (flapping flight).
        #   • spectral_flatness (Wiener entropy) — geometric/arithmetic
        #     mean ratio of PSD, another measure of tonal vs. noise-like.
        feats.update(self._spectral_features(rcss, p))

        # ── 5. Streak / run-length features ──────────────────────────
        # Count consecutive samples above and below the mean RCS (dB).
        # Raptors: long low-variance glide streaks broken by short high
        # spikes.  Songbirds: alternating short above/below runs from
        # bounding flight.  Geese / ducks: mostly above mean (large RCS).
        db_mean = feats[f"{p}db_mean"]
        above = [1 if v >= db_mean else 0 for v in rcss]
        feats[f"{p}streak_above_max"] = self._max_run(above, 1)
        feats[f"{p}streak_below_max"] = self._max_run(above, 0)
        feats[f"{p}streak_above_mean"] = self.safe_div(self._mean_run(above, 1), n)
        feats[f"{p}frac_above_mean"] = sum(above) / n

        # ── 5b. RCS first-difference (rate of change) ────────────────
        # High |dRCS/dt| indicates rapid flock reshaping (wader flocks)
        # or flap-glide transitions.  Distinct from high variance alone,
        # which could come from slow drift.
        rcs_diffs = [abs(rcss[i + 1] - rcss[i]) for i in range(n - 1)]
        feats[f"{p}diff_mean"] = sum(rcs_diffs) / len(rcs_diffs)
        feats[f"{p}diff_std"] = _rcs_pstdev(rcs_diffs)
        feats[f"{p}diff_max"] = max(rcs_diffs)

        # ── 6. Histogram entropy (dB domain) ─────────────────────────
        # Measures how spread the RCS distribution is.
        # Flocks and mixed signals produce flat histograms (high entropy).
        # Uniform steady targets (clutter, large geese) produce peaky
        # histograms (low entropy).
        feats[f"{p}hist_entropy"] = self._histogram_entropy(
            rcss,
            n_bins=16,
            lo=feats[f"{p}db_p05"],
            hi=feats[f"{p}db_p95"],
        )

        # ── Within-track z-scored RCS ─────────────────────────────
        # Removes absolute RCS level (which shifts with aspect angle,
        # range, and atmospheric attenuation) and keeps only the
        # *pattern* of RCS variation within the track.
        db_std_val = feats[f"{p}db_std"]
        if db_std_val > 0:
            feats[f"{p}db_zscore_range"] = feats[f"{p}db_range"] / db_std_val
            feats[f"{p}db_zscore_iqr"] = feats[f"{p}db_iqr"] / db_std_val
        else:
            feats[f"{p}db_zscore_range"] = NaN
            feats[f"{p}db_zscore_iqr"] = NaN

        # rcs_db_p75 is doubly-dangerous (KS=0.200, adv=0.012).
        # Normalize percentiles relative to within-track distribution
        # to remove absolute RCS level shifts.

        # P75 relative to track median — captures upper-tail shape
        # independent of the absolute RCS level
        feats[f"{p}db_p75_rel"] = feats[f"{p}db_p75"] - feats[f"{p}db_median"]

        # IQR / p5-p95 range ratio — how concentrated is the middle 50%
        # vs the full spread? Species-intrinsic: reflects wingbeat
        # modulation depth relative to aspect-angle variation.
        if feats[f"{p}db_p5_p95_range"] > 0:
            feats[f"{p}db_iqr_concentration"] = self.safe_div(
                feats[f"{p}db_iqr"], feats[f"{p}db_p5_p95_range"]
            )
        else:
            feats[f"{p}db_iqr_concentration"] = NaN

        # Linear-domain CV is already computed (rcs_lin_cv).
        # Add the dB-domain CV for complementary signal.
        feats[f"{p}db_cv"] = (
            self.safe_div(feats[f"{p}db_std"], abs(feats[f"{p}db_mean"]))
            if feats[f"{p}db_mean"] != 0
            else NaN
        )

        return feats

    # ── Private helpers ───────────────────────────────────────────────

    @staticmethod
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

    @staticmethod
    def _skewness(values: List[float]) -> float:
        """Population skewness (Fisher).  NaN if std == 0 or n < 3."""
        n = len(values)
        if n < 3:
            return NaN
        mean = sum(values) / n
        m2 = sum((v - mean) ** 2 for v in values) / n
        m3 = sum((v - mean) ** 3 for v in values) / n
        if m2 == 0:
            return NaN
        return m3 / (m2**1.5)

    @staticmethod
    def _kurtosis(values: List[float]) -> float:
        """Excess kurtosis (Fisher, normal = 0).  NaN if std == 0 or n < 4."""
        n = len(values)
        if n < 4:
            return NaN
        mean = sum(values) / n
        m2 = sum((v - mean) ** 2 for v in values) / n
        m4 = sum((v - mean) ** 4 for v in values) / n
        if m2 == 0:
            return NaN
        return m4 / (m2**2) - 3.0

    @staticmethod
    def _autocorr(values: List[float], lag: int) -> float:
        """
        Normalised autocorrelation at *lag* samples.

        Normalised by the total variance (not by n - lag) so that the
        result is always in [−1, 1].  Returns NaN if n ≤ lag or var == 0.
        """
        n = len(values)
        if n <= lag + 1:
            return NaN
        mean = sum(values) / n
        var = sum((v - mean) ** 2 for v in values)
        if var == 0:
            return NaN
        cov = sum((values[i] - mean) * (values[i + lag] - mean) for i in range(n - lag))
        return cov / var

    @staticmethod
    def _max_run(flags: List[int], target: int) -> float:
        """Length of the longest consecutive run of *target* in *flags*."""
        best = cur = 0
        for f in flags:
            if f == target:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return float(best)

    @staticmethod
    def _mean_run(flags: List[int], target: int) -> float:
        """Mean length of all runs of *target* in *flags*.  0 if none."""
        runs, cur = [], 0
        for f in flags:
            if f == target:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
        return float(sum(runs) / len(runs)) if runs else 0.0

    @staticmethod
    def _histogram_entropy(
        values: List[float], n_bins: int, lo: float, hi: float
    ) -> float:
        """
        Shannon entropy of a fixed-width histogram.

        Using the 5th–95th percentile range as [lo, hi] prevents a single
        extreme outlier from collapsing all mass into one bin.
        """
        if hi <= lo or len(values) < 2:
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

    @staticmethod
    def _spectral_features(rcss: List[float], p: str) -> Dict[str, float]:
        """
        Welch PSD features on the detrended dB RCS time series.

        Sampling rate is 1 Hz (one measurement per radar rotation).
        Detrending (subtracting the linear trend) removes slow drift so
        that spectral content reflects wing-beat modulation, not altitude
        or aspect-angle changes.

        Features returned:
            dominant_freq    — Hz of peak PSD bin (0 = no clear periodicity)
            spectral_entropy — Shannon entropy of the normalised PSD
            spectral_flatness— Wiener entropy: geometric/arithmetic PSD ratio
                               ≈ 1 for white noise, ≈ 0 for tonal signal
        """
        out: Dict[str, float] = {
            f"{p}dominant_freq": NaN,
            f"{p}spectral_entropy": NaN,
            f"{p}spectral_flatness": NaN,
        }
        n = len(rcss)
        if n < 8:  # Welch needs enough points for at least one segment
            return out
        if not _SCIPY_OK:
            return out

        # Detrend: subtract least-squares linear fit
        times = list(range(n))
        slope = BaseFeatureSet.linear_slope(times, rcss)
        intercept = (sum(rcss) / n) - slope * (sum(times) / n)
        detrended = [v - (slope * t + intercept) for t, v in zip(times, rcss)]

        # Welch PSD — nperseg capped at n//2 so short tracks don't crash
        nperseg = min(n, max(4, n // 2))
        freqs, psd = _scipy_welch(detrended, fs=1.0, nperseg=nperseg)

        # Exclude DC (index 0) to focus on oscillatory content
        freqs = freqs[1:]
        psd = psd[1:]
        if len(psd) == 0 or sum(psd) == 0:
            return out

        total_power = sum(psd)
        norm_psd = [s / total_power for s in psd]

        # Dominant frequency
        peak_idx = max(range(len(psd)), key=lambda i: psd[i])
        out[f"{p}dominant_freq"] = float(freqs[peak_idx])

        # Spectral entropy (Shannon, nats)
        entropy = 0.0
        for s in norm_psd:
            if s > 0:
                entropy -= s * math.log(s)
        out[f"{p}spectral_entropy"] = entropy

        # Spectral flatness (Wiener entropy)
        arith_mean = total_power / len(psd)
        if any(s <= 0 for s in psd):
            geom_mean = 0.0
        else:
            geom_mean = math.exp(sum(math.log(s) for s in psd) / len(psd))

        out[f"{p}spectral_flatness"] = geom_mean / arith_mean if arith_mean > 0 else NaN

        # Spectral centroid — "centre of mass" of the PSD.
        # Higher centroid → energy concentrated at higher frequencies
        # (fast wing-beat modulation, songbirds).
        # Lower centroid → energy in low frequencies (slow flap, soaring).
        centroid = sum(f * s for f, s in zip(freqs, norm_psd))
        out[f"{p}spectral_centroid"] = centroid

        # Peak-to-total energy ratio — how dominant the peak frequency is.
        # High ratio → clear periodic modulation (steady flapping).
        # Low ratio  → broadband / noisy signal (soaring, clutter).
        peak_power = psd[peak_idx]
        out[f"{p}spectral_peak_ratio"] = peak_power / total_power

        return out

    @staticmethod
    def _fill_nans(p: str) -> Dict[str, float]:
        """
        Return a dict of all feature keys set to NaN.

        Called when the track is too short (n < 2) to compute anything.
        Ensures every track produces the same column schema regardless of
        length, which is required for a consistent DataFrame.
        """
        suffixes = [
            # dB statistics
            "db_mean",
            "db_std",
            "db_min",
            "db_max",
            "db_range",
            "db_p05",
            "db_p25",
            "db_median",
            "db_p75",
            "db_p95",
            "db_iqr",
            "db_p5_p95_range",
            "db_skewness",
            "db_kurtosis",
            # linear statistics
            "lin_mean",
            "lin_std",
            "lin_median",
            "lin_p05",
            "lin_p95",
            "lin_iqr",
            "lin_mean_db",
            "lin_skewness",
            "lin_kurtosis",
            "lin_cv",
            "log_lin_range",
            "log_lin_std",
            # autocorrelation
            "autocorr_lag1",
            "autocorr_lag2",
            "autocorr_lag3",
            # spectral
            "dominant_freq",
            "spectral_entropy",
            "spectral_flatness",
            "spectral_centroid",
            "spectral_peak_ratio",
            # streak / run-length
            "streak_above_max",
            "streak_below_max",
            "streak_above_mean",
            "frac_above_mean",
            # histogram entropy
            "hist_entropy",
            # within-track z-scored
            "db_zscore_range",
            "db_zscore_iqr",
            "db_p75_rel",
            "db_iqr_concentration",
            "db_cv",
            # extended autocorrelation
            "autocorr_lag5",
            "autocorr_lag10",
            "autocorr_lag15",
            "autocorr_lag20",
            "peak_autocorr_lag",
            "peak_autocorr_val",
            # RCS first-difference
            "diff_mean",
            "diff_std",
            "diff_max",
        ]
        return {f"{p}{s}": NaN for s in suffixes}


def _log_lin_std(values: list[float]) -> float:
    """Population std of log-linear RCS values."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / n)


def _rcs_pstdev(values: list[float]) -> float:
    """Population std dev."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / n)
