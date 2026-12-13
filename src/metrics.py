"""Forecast quality, one row per record; ``summarize`` averages per patient first.

    mae             pointwise voltage error (mV)
    dtw_mae         error after a +-100 ms time alignment (mV)
    template_mae    error of the median beat shape (mV)
    beat_timing_ms  distance between predicted and true R peaks (ms, capped at 300)

All are lower-is-better. MAE is an error in millivolts, not an accuracy percentage.
Beats are detected on lead II of [true history | segment], keeping only beats inside the
forecast window. A forecast without detectable beats gets a flat template.
"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit

from src.baselines import FS, r_peaks

PRE, POST = 25, 45  # median-beat window around R (samples)
PR_OFFSET = -8  # PR level used as the template baseline (samples before R)
DTW_BAND = 10  # Sakoe-Chiba half-width (samples = 100 ms)
TIMING_CAP = 30  # samples = 300 ms
METRICS = ("mae", "dtw_mae", "template_mae", "beat_timing_ms")


@njit(cache=True)
def _dtw(a: np.ndarray, b: np.ndarray, band: int) -> float:
    n = len(a)
    prev = np.full(n + 1, np.inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur = np.full(n + 1, np.inf)
        for j in range(max(1, i - band), min(n, i + band) + 1):
            cur[j] = abs(a[i - 1] - b[j - 1]) + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[n] / n


def dtw_mae(y: np.ndarray, yhat: np.ndarray, band: int = DTW_BAND) -> float:
    """Banded DTW with absolute cost, divided by length, averaged over leads."""
    y, yhat = y.astype(np.float64), yhat.astype(np.float64)
    return float(np.mean([_dtw(y[:, j], yhat[:, j], band) for j in range(y.shape[1])]))


def detect_beats(history: np.ndarray, segment: np.ndarray) -> np.ndarray:
    """R peaks inside ``segment``, detected with the history as lead-in."""
    if np.ptp(segment[:, 1]) < 1e-6:
        return np.array([], dtype=int)
    peaks = r_peaks(np.concatenate([history[:, 1], segment[:, 1]])) - len(history)
    return peaks[peaks >= 0]


def median_beat(segment: np.ndarray, peaks: np.ndarray) -> np.ndarray | None:
    """Median beat (PRE + POST, 12) relative to the PR level, or None without a full beat."""
    peaks = peaks[(peaks >= PRE) & (peaks + POST <= len(segment))]
    if len(peaks) == 0:
        return None
    beat = np.median(np.stack([segment[p - PRE : p + POST] for p in peaks]), axis=0)
    return beat - beat[PRE + PR_OFFSET]


def beat_timing_ms(predicted: np.ndarray, true: np.ndarray, cap: int = TIMING_CAP) -> float:
    """Symmetric mean distance from each beat to the nearest beat of the other sequence."""
    if len(predicted) == 0 and len(true) == 0:
        return 0.0
    if len(predicted) == 0 or len(true) == 0:
        return cap * 1000 / FS
    d = np.abs(true[:, None] - predicted[None, :])
    both = (np.minimum(d.min(1), cap).mean() + np.minimum(d.min(0), cap).mean()) / 2
    return float(both * 1000 / FS)


def record_metrics(args: tuple[np.ndarray, np.ndarray, np.ndarray, bool]) -> dict[str, float]:
    """All metrics for one record: ``(history, y, yhat, with_dtw)``."""
    history, y, yhat, with_dtw = args
    true_peaks, pred_peaks = detect_beats(history, y), detect_beats(history, yhat)
    row = {
        "mae": float(np.abs(yhat - y).mean()),
        "dtw_mae": dtw_mae(y, yhat) if with_dtw else np.nan,
        "template_mae": np.nan,
        "beat_timing_ms": beat_timing_ms(pred_peaks, true_peaks),
    }
    true_beat = median_beat(y, true_peaks)
    if true_beat is not None:
        pred_beat = median_beat(yhat, pred_peaks)
        if pred_beat is None:
            pred_beat = np.zeros_like(true_beat)
        row["template_mae"] = float(np.abs(pred_beat - true_beat).mean())
    return row


def evaluate(
    history: np.ndarray,
    y: np.ndarray,
    yhat: np.ndarray,
    with_dtw: bool = True,
    workers: int = 1,
) -> pd.DataFrame:
    """Per-record metrics for forecasts ``yhat`` of the true futures ``y``."""
    jobs = [(np.asarray(history[i]), np.asarray(y[i]), yhat[i], with_dtw) for i in range(len(y))]
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(record_metrics, jobs, chunksize=16)
    else:
        rows = [record_metrics(job) for job in jobs]
    return pd.DataFrame(rows, columns=list(METRICS))


def summarize(per_record: pd.DataFrame, patient_id: pd.Series) -> dict[str, float]:
    """Patient-macro mean: average each patient's records, then average the patients."""
    per_patient = per_record.groupby(patient_id.to_numpy()).mean()
    return {m: float(per_patient[m].mean()) for m in METRICS if per_patient[m].notna().any()}
