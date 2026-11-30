import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from long_horizon_pilot import (  # noqa: E402
    RatePipeline,
    baseline,
    baseline_ext,
    load_checkpoint,
    pick_patients,
)

from ptbxl_forecast.models import (  # noqa: E402
    CNNLSTMForecaster,
    GatedBaselineCNNLSTM,
    WarpedBaselineCNNLSTM,
)
from ptbxl_forecast.preprocessing import Pipeline, pack_baseline  # noqa: E402
from ptbxl_forecast.training import predict, train_forecaster  # noqa: E402


@pytest.mark.parametrize("rate", [50, 100])
@pytest.mark.parametrize("gated", [False, True])
def test_pipeline_resamples_history_and_restores_forecast_grid(rate, gated):
    rng = np.random.default_rng(42)
    history, horizon = 600, 390
    records = rng.normal(size=(2, history + horizon, 12))
    baseline = rng.normal(size=(2, horizon, 12))
    data = pack_baseline(records, baseline, history) if gated else records
    pipe = RatePipeline(Pipeline("decompose_0.67", "none", False), history, horizon, rate, gated)
    pipe.fit(data[:, :history], [1, 2])
    inputs = pipe.inputs(data[:, :history])
    targets = pipe.targets(data[:, history:], data[:, :history])
    factor = 100 // rate
    assert inputs.shape == (2, history // factor, 36 if gated else 24)
    assert targets.shape == (2, horizon // factor, 12)
    assert pipe.outputs(targets, data[:, :history]).shape == (2, horizon, 12)
    if gated:
        np.testing.assert_allclose(
            inputs[:, -horizon // factor :, 24:], pipe.down(baseline), rtol=1e-6
        )
        np.testing.assert_array_equal(inputs[:, : -horizon // factor, 24:], 0)


def test_inputs_are_independent_of_future():
    rng = np.random.default_rng(0)
    records = rng.normal(size=(2, 990, 12))
    pipe = RatePipeline(Pipeline("decompose_0.67", "none", False), 600, 390, 50, False)
    pipe.fit(records[:, :600], [1, 2])
    expected = pipe.inputs(records[:, :600])
    records[:, 600:] += 1000
    np.testing.assert_array_equal(expected, pipe.inputs(records[:, :600]))


def test_downsampling_suppresses_above_nyquist_frequencies():
    time = np.arange(600) / 100
    tones = np.stack([np.sin(2 * np.pi * 5 * time), np.sin(2 * np.pi * 35 * time)], axis=1)
    pipe = RatePipeline(Pipeline("none", "none", False), 600, 390, 50, False)
    downsampled = pipe.down(tones[None])[0, 20:-20]
    rms = np.sqrt(np.mean(downsampled**2, axis=0))
    assert rms[0] > 0.6
    assert rms[1] < 0.02


@pytest.mark.parametrize("rate", [50, 100])
@pytest.mark.parametrize("gated", [False, True])
def test_training_and_prediction_on_both_grids(rate, gated):
    rng = np.random.default_rng(42)
    history, horizon = 60, 30
    records = rng.normal(size=(4, history + horizon, 12)).astype(np.float32)
    if gated:
        records = pack_baseline(records, np.zeros((4, horizon, 12), np.float32), history)
    pipe = RatePipeline(Pipeline("none", "none", False), history, horizon, rate, gated)
    pipe.fit(records[:2, :history], [1, 2])
    model_class = GatedBaselineCNNLSTM if gated else CNNLSTMForecaster
    model = model_class(
        in_channels=12, horizon=horizon // (100 // rate), width=4, hidden=4, layers=1
    )
    info = train_forecaster(
        model, pipe, records[:2], records[2:], history, horizon, seed=42, epochs=1, threads=1
    )
    pred = predict(model, pipe, records[2:, :history])
    assert info["epochs_run"] == 1
    assert pred.shape == (2, horizon, 12)
    assert np.isfinite(pred).all()


def test_saved_gated_model_round_trip(tmp_path):
    kwargs = {
        "in_channels": 24,
        "out_leads": 12,
        "horizon": 15,
        "width": 4,
        "hidden": 4,
        "layers": 1,
    }
    original = GatedBaselineCNNLSTM(**kwargs).eval()
    path = tmp_path / "model.pt"
    torch.save(
        {
            "state_dict": original.state_dict(),
            "model": "gated",
            "model_kwargs": kwargs,
            "history": 60,
            "horizon": 30,
            "rate": 50,
            "filter": "decompose_0.67",
            "scaler": "none",
        },
        path,
    )
    restored, pipe = load_checkpoint(path)
    history = np.random.default_rng(42).normal(size=(2, 60, 12))
    packed = pack_baseline(history, np.zeros((2, 30, 12)), 60)
    np.testing.assert_array_equal(predict(original, pipe, packed), predict(restored, pipe, packed))


def test_patient_sampling_keeps_all_records_together():
    import pandas as pd

    meta = pd.DataFrame({"patient_id": [1, 1, 2, 3, 3]})
    subset = pick_patients(meta, 2, 0)
    assert subset.patient_id.nunique() == 2
    for patient in subset.patient_id.unique():
        assert len(subset[subset.patient_id == patient]) == len(meta[meta.patient_id == patient])
    with pytest.raises(ValueError):
        pick_patients(meta, 4, 0)
    assert pick_patients(meta, 0, 0).equals(meta)
    with pytest.raises(ValueError):
        pick_patients(meta, -1, 0)


def _ecg_like(n_records, length, seed=0):
    """Gaussian 'beats' every ~0.8 s on all leads, plus noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    out = np.zeros((n_records, length, 12))
    for i in range(n_records):
        period = rng.uniform(70, 90)
        for beat in np.arange(rng.uniform(0, period), length, period):
            out[i] += np.exp(-0.5 * ((t - beat) / 2.0) ** 2)[:, None] * rng.uniform(0.5, 1.5, 12)
    return out + rng.normal(0, 0.01, out.shape)


def test_extended_baseline_matches_sn4_inside_the_horizon():
    records = _ecg_like(3, 990)
    ext = baseline_ext(records, 700, 290, 45)
    assert ext.shape == (3, 380, 12)
    np.testing.assert_allclose(ext[:, 45:335], baseline(records, 700, 290), atol=1e-6)
    assert np.isfinite(ext).all()


def _warp_model():
    return WarpedBaselineCNNLSTM(
        24, 12, 290, width=4, hidden=4, layers=1, margin=45, max_shift=20, max_scale=0.08
    )


def test_warp_starts_as_identity_and_shifts_the_baseline():
    model = _warp_model()
    for m in model.modules():  # as train_forecaster's re-initialisation does
        if callable(getattr(m, "reset_parameters", None)):
            m.reset_parameters()
    x = torch.randn(2, 700, 36)
    with torch.no_grad():
        model.body.head.weight.zero_(), model.body.head.bias.zero_()
        torch.testing.assert_close(model(x), x[:, -335:-45, 24:])
        model.warp.bias.copy_(torch.tensor([np.arctanh(3 / 20), 0.0]))  # shift by 3 samples
        torch.testing.assert_close(model(x), x[:, -332:-42, 24:], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        WarpedBaselineCNNLSTM(24, horizon=290, margin=10, max_shift=20, max_scale=0.08)


def test_warp_learns_a_constant_shift():
    torch.manual_seed(0)
    model = _warp_model()
    x = torch.zeros(8, 700, 36)
    x[:, -380:, 24:] = torch.sin(torch.arange(380.0) / 6)[None, :, None]
    target = x[:, -330:-40, 24:].clone()  # sn4 read 5 samples later
    with torch.no_grad():
        model.body.head.weight.zero_(), model.body.head.bias.zero_()
    opt = torch.optim.Adam(model.warp.parameters(), lr=0.05)
    l1 = torch.nn.functional.l1_loss
    start = l1(model(x), target).item()
    for _ in range(400):
        opt.zero_grad()
        l1(model(x), target).backward()
        opt.step()
    assert l1(model(x), target).item() < 0.05 * start


def test_saved_warp_model_round_trip(tmp_path):
    original = _warp_model().eval()
    with torch.no_grad():
        original.warp.bias.fill_(0.3)
    path = tmp_path / "warp.pt"
    kwargs = {"in_channels": 24, "out_leads": 12, "horizon": 290, "width": 4, "hidden": 4,
              "layers": 1, "margin": 45, "max_shift": 20, "max_scale": 0.08}  # fmt: skip
    torch.save(
        {"state_dict": original.state_dict(), "model": "warp", "model_kwargs": kwargs,
         "history": 700, "horizon": 290, "rate": 100, "filter": "decompose_0.67",
         "scaler": "none"},
        path,
    )  # fmt: skip
    restored, pipe = load_checkpoint(path)
    records = _ecg_like(2, 700)
    packed = pack_baseline(records, baseline_ext(records, 700, 290, 45), 700)
    np.testing.assert_array_equal(predict(original, pipe, packed), predict(restored, pipe, packed))
