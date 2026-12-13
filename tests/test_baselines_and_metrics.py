import numpy as np

from src import baselines, metrics
from tests.conftest import HISTORY, HORIZON, synthetic_records


def test_sn4_continues_a_regular_rhythm():
    record = synthetic_records(1, seed=3)[0]
    history, future = record[:HISTORY], record[HISTORY:]
    sn4_error = np.abs(baselines.sn4(history, HORIZON) - future).mean()
    flat_error = np.abs(baselines.flat(history[None], HORIZON)[0] - future).mean()
    assert sn4_error < 0.5 * flat_error


def test_flat_repeats_the_median():
    history = np.arange(5 * 12, dtype=np.float32).reshape(1, 5, 12)
    forecast = baselines.flat(history, 3)
    assert forecast.shape == (1, 3, 12)
    np.testing.assert_allclose(forecast[0, 0], np.median(history[0], axis=0))


def test_perfect_forecast_scores_zero():
    record = synthetic_records(1, seed=4)[0]
    history, future = record[:HISTORY], record[HISTORY:]
    row = metrics.record_metrics((history, future, future.copy(), True))
    assert row["mae"] == 0 and row["dtw_mae"] == 0
    assert row["template_mae"] == 0 and row["beat_timing_ms"] == 0


def test_flat_forecast_gets_the_timing_cap():
    record = synthetic_records(1, seed=5)[0]
    history, future = record[:HISTORY], record[HISTORY:]
    row = metrics.record_metrics((history, future, np.zeros_like(future), False))
    assert row["beat_timing_ms"] == metrics.TIMING_CAP * 10
    assert np.isnan(row["dtw_mae"])


def test_beat_timing_is_symmetric_and_capped():
    assert metrics.beat_timing_ms(np.array([10, 50]), np.array([12, 50])) == 10.0
    assert metrics.beat_timing_ms(np.array([10]), np.array([200])) == 300.0
    assert metrics.beat_timing_ms(np.array([], int), np.array([], int)) == 0.0


def test_summary_weights_patients_equally():
    import pandas as pd

    per_record = pd.DataFrame({m: [1.0, 1.0, 1.0, 4.0] for m in metrics.METRICS})
    patients = pd.Series([1, 1, 1, 2])
    assert metrics.summarize(per_record, patients)["mae"] == 2.5
