"""Forecasts that need no training: flat and ``sn4`` (repeat the last cycles).

``sn4`` also feeds the gated and additive models. It is computed from the observed
history only, so it is a legitimate input, not a peek at the future.
"""

from __future__ import annotations

import warnings

import numpy as np

FS = 100
K_CYCLES = 4


def r_peaks(signal: np.ndarray) -> np.ndarray:
    """R-peak indices of a 1-D 100 Hz signal (empty if detection fails)."""
    import neurokit2 as nk

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clean = nk.ecg_clean(signal.astype(np.float64), sampling_rate=FS)
            _, info = nk.ecg_peaks(clean, sampling_rate=FS)
        return np.asarray(info["ECG_R_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)


def estimate_period(history: np.ndarray, peaks: np.ndarray) -> float:
    """Cycle length in samples (fractional), from the multi-lead autocorrelation.

    The autocorrelation of the first difference emphasises QRS complexes and ignores
    baseline wander. The search is restricted to 0.75-1.25 x the median R-R interval.
    """
    d = np.diff(history, axis=0)
    d = d - d.mean(axis=0)
    n = len(d)
    spectrum = np.fft.rfft(d, 2 * n, axis=0)
    acf = np.fft.irfft(np.abs(spectrum) ** 2, axis=0)[:n].sum(axis=1)
    acf = acf / np.arange(n, 0, -1)
    if acf[0] > 0:
        acf = acf / acf[0]

    rr = np.diff(peaks)
    rr = rr[(rr >= 0.25 * FS) & (rr <= 2.0 * FS)]
    max_lag = min(n // 2, 2 * FS)
    lo, hi = int(0.25 * FS), max_lag
    if len(rr) >= 2:
        median_rr = float(np.median(rr))
        lo = int(max(0.25 * FS, 0.75 * median_rr))
        hi = int(min(max_lag, np.ceil(1.25 * median_rr)))
        if hi <= lo + 1:
            lo, hi = int(0.25 * FS), max_lag

    lag = lo + int(np.argmax(acf[lo : hi + 1]))
    if 0 < lag < len(acf) - 1:  # parabolic refinement to a fractional lag
        y0, y1, y2 = acf[lag - 1], acf[lag], acf[lag + 1]
        curvature = y0 - 2 * y1 + y2
        if curvature < 0:
            return lag + float(np.clip(0.5 * (y0 - y2) / curvature, -0.5, 0.5))
    return float(lag)


def _interpolate(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    positions = np.clip(positions, 0, len(x) - 1)
    i0 = np.floor(positions).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (positions - i0)[:, None]
    return x[i0] * (1 - w) + x[i1] * w


def repeat_cycles(history: np.ndarray, period: float, horizon: int, k_max: int) -> np.ndarray:
    """Average of up to ``k_max`` previous cycles, each shifted to the last cycle's level."""
    n = len(history)
    t = np.arange(horizon)
    cycles_ahead = np.ceil((t + 1) / period)
    predictions, levels = [], []
    for k in range(k_max):
        positions = n + t - period * (cycles_ahead + k)
        if positions.min() < 0:
            break
        predictions.append(_interpolate(history, positions))
        start = int(round(n - period * (k + 1)))
        stop = int(round(n - period * k))
        levels.append(history[max(start, 0) : stop].mean(axis=0))
    if not predictions:  # period longer than the history: wrap one cycle
        return _interpolate(history, n - period + (t % period))
    centred = [p - level for p, level in zip(predictions, levels, strict=True)]
    return np.mean(centred, axis=0) + levels[0]


def sn4(history: np.ndarray, horizon: int) -> np.ndarray:
    """Seasonal-naive forecast from 4 cycles, shape (horizon, 12)."""
    history = history.astype(np.float64)
    period = estimate_period(history, r_peaks(history[:, 1]))
    return repeat_cycles(history, period, horizon, K_CYCLES).astype(np.float32)


def flat(history: np.ndarray, horizon: int) -> np.ndarray:
    """Median of each lead's history, repeated. Shapes (n, H, 12) -> (n, horizon, 12)."""
    level = np.median(history, axis=1, keepdims=True)
    return np.repeat(level, horizon, axis=1).astype(np.float32)
