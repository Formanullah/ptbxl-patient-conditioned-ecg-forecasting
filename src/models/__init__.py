"""Forecasting models. All share one signature: ``model(history, sn4) -> forecast``.

    history   (batch, 700, 12)  observed ECG, mV
    sn4       (batch, 290, 12)  repeated-cycle baseline from the same history
    forecast  (batch, 290, 12)  mV

``cnn_lstm`` and ``transformer`` ignore ``sn4``. ``gated`` and ``additive`` add a learned
correction to it:

    gated:     forecast = sigmoid(gate(h)) * sn4 + correction(h)
    additive:  forecast = sn4 + correction(h)

The latest model, ``blend``, is not trained separately: it averages the trained
``additive`` and ``gated`` ensembles (see ``src.forecaster.forecast``).
"""

from __future__ import annotations

from typing import Any

from torch import nn

from src.models.cnn_lstm import CNNLSTM, SN4CNNLSTM
from src.models.patchtst_independent import PatchTSTIndependentForecaster
from src.models.tft_temporal import TFTTemporalForecaster
from src.models.transformer import Transformer

MODEL_NAMES = (
    "cnn_lstm",
    "transformer",
    "gated",
    "additive",
    "patchtst_independent",
    "tft_temporal",
)


def build_model(name: str, settings: dict[str, Any], history: int, horizon: int) -> nn.Module:
    """Create a model from its ``models.<name>`` section of the configuration."""
    if name == "cnn_lstm":
        return CNNLSTM(horizon, **settings)
    if name == "transformer":
        return Transformer(history, horizon, **settings)
    if name == "patchtst_independent":
        return PatchTSTIndependentForecaster(**{"seq_len": history, **settings}, horizon=horizon)
    if name == "tft_temporal":
        if horizon > history:
            raise ValueError("tft_temporal needs a horizon no longer than its history")
        return TFTTemporalForecaster(horizon=horizon, **settings)
    if name in ("gated", "additive"):
        return SN4CNNLSTM(horizon, **settings, use_gate=name == "gated")
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
