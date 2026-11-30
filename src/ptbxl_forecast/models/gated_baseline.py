"""CNN-LSTM conditioned on a causal baseline forecast (Phase 10, ``sn4`` residual).

    forecast = sigmoid(gate(h)) * baseline + correction(h)

``h`` is the CNN-LSTM's summary of the history. The gate (per horizon step and lead) says
how far to trust the repeated cycles; the correction is the plain CNN-LSTM head. A
closed gate gives the Phase 9 CNN-LSTM, an open gate with zero correction gives the
baseline. ``additive=True`` (ablation) drops the gate: baseline + correction.
``gate_floor`` keeps at least that share of the baseline,
``gate = floor + (1 - floor) * sigmoid(...)``, so beats cannot be damped away. Input: ``preprocessing.BaselineConditioned`` channels, i.e. the history
channels followed by ``out_leads`` channels whose last ``horizon`` steps hold the
baseline forecast.
"""

from __future__ import annotations

import torch
from torch import nn

from .cnn_lstm import CNNLSTMForecaster


class GatedBaselineCNNLSTM(nn.Module):
    def __init__(
        self, in_channels: int = 24, out_leads: int = 12, horizon: int = 290,
        width: int = 64, hidden: int = 128, layers: int = 2, additive: bool = False,
        gate_floor: float = 0.0,
    ):  # fmt: skip
        super().__init__()
        if not 0.0 <= gate_floor < 1.0:
            raise ValueError("gate_floor must be in [0, 1)")
        self.gate_floor = gate_floor
        self.in_channels, self.horizon, self.out_leads = in_channels, horizon, out_leads
        self.additive = additive
        self.body = CNNLSTMForecaster(in_channels, out_leads, horizon, width, hidden, layers)
        self.gate = nn.Linear(hidden, horizon * out_leads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hist, base = x[..., : self.in_channels], x[:, -self.horizon :, self.in_channels :]
        b = self.body
        z = b.stem(hist.transpose(1, 2)).transpose(1, 2)
        out, _ = b.lstm(z)
        h = out[:, -1]
        corr = b.head(h).view(-1, self.horizon, self.out_leads)
        if self.additive:  # ablation: baseline + correction, no gate
            return base + corr
        gate = torch.sigmoid(self.gate(h)).view(-1, self.horizon, self.out_leads)
        if self.gate_floor:
            gate = self.gate_floor + (1.0 - self.gate_floor) * gate
        return gate * base + corr


class _ZeroLinear(nn.Linear):
    """Linear layer that (re)initialises to zero, so the warp starts as the identity."""

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)


class WarpedBaselineCNNLSTM(nn.Module):
    """``sn4`` re-timed per record, plus a correction (no gate):

        forecast(t) = ext(margin + shift + t * (1 + scale)) + correction(h)(t)

    ``ext`` is the baseline forecast for times ``-margin .. horizon + margin - 1``, packed in
    the last ``horizon + 2 * margin`` steps of the extra channels. ``shift`` (samples) and
    ``scale`` are bounded by ``tanh`` to ``max_shift`` and ``max_scale``; both start at zero,
    so the untrained warp reproduces the baseline exactly.
    """

    def __init__(
        self, in_channels: int = 24, out_leads: int = 12, horizon: int = 290,
        width: int = 64, hidden: int = 128, layers: int = 2,
        margin: int = 45, max_shift: float = 20.0, max_scale: float = 0.08,
    ):  # fmt: skip
        super().__init__()
        if margin < max_shift + (horizon - 1) * max_scale:
            raise ValueError("margin must cover max_shift + (horizon - 1) * max_scale")
        self.in_channels, self.horizon, self.out_leads = in_channels, horizon, out_leads
        self.margin, self.max_shift, self.max_scale = margin, max_shift, max_scale
        self.body = CNNLSTMForecaster(in_channels, out_leads, horizon, width, hidden, layers)
        self.warp = _ZeroLinear(hidden, 2)

    def timing(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = torch.tanh(self.warp(h))
        return a[:, 0] * self.max_shift, a[:, 1] * self.max_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = self.horizon + 2 * self.margin
        hist, ext = x[..., : self.in_channels], x[:, -length:, self.in_channels :]
        b = self.body
        z = b.stem(hist.transpose(1, 2)).transpose(1, 2)
        out, _ = b.lstm(z)
        h = out[:, -1]
        corr = b.head(h).view(-1, self.horizon, self.out_leads)
        shift, scale = self.timing(h)
        t = torch.arange(self.horizon, dtype=x.dtype, device=x.device)
        pos = self.margin + shift[:, None] + t[None] * (1 + scale[:, None])
        pos = pos.clamp(0, length - 1)
        i0 = pos.detach().floor().clamp(max=length - 2).long()
        w = (pos - i0).unsqueeze(-1)
        idx = i0.unsqueeze(-1).expand(-1, -1, self.out_leads)
        e0, e1 = ext.gather(1, idx), ext.gather(1, idx + 1)
        return e0 * (1 - w) + e1 * w + corr
