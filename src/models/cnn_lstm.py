"""CNN-LSTM forecasters: plain, and corrections of the ``sn4`` baseline (gated/additive)."""

from __future__ import annotations

import torch
from torch import nn

N_LEADS = 12


class CNNLSTM(nn.Module):
    """Two strided convolutions (700 -> 175 steps), a stacked LSTM and a linear head."""

    def __init__(self, horizon: int, width: int = 64, hidden: int = 128, layers: int = 2):
        super().__init__()
        self.horizon = horizon
        self.stem = nn.Sequential(
            nn.Conv1d(N_LEADS, width, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(width, width, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(width, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, horizon * N_LEADS)

    def encode(self, history: torch.Tensor) -> torch.Tensor:
        """Summary ``h`` of the history: the LSTM's last hidden output, (batch, hidden)."""
        z = self.stem(history.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(z)
        return out[:, -1]

    def forward(self, history: torch.Tensor, sn4: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(history)).view(-1, self.horizon, N_LEADS)


class SN4CNNLSTM(nn.Module):
    """CNN-LSTM that corrects the ``sn4`` baseline, with (``gated``) or without a gate."""

    def __init__(
        self,
        horizon: int,
        width: int = 64,
        hidden: int = 128,
        layers: int = 2,
        use_gate: bool = True,
    ):
        super().__init__()
        self.horizon, self.use_gate = horizon, use_gate
        self.body = CNNLSTM(horizon, width, hidden, layers)
        self.gate = nn.Linear(hidden, horizon * N_LEADS) if use_gate else None

    def forward(self, history: torch.Tensor, sn4: torch.Tensor) -> torch.Tensor:
        h = self.body.encode(history)
        correction = self.body.head(h).view(-1, self.horizon, N_LEADS)
        if self.gate is None:
            return sn4 + correction
        gate = torch.sigmoid(self.gate(h)).view(-1, self.horizon, N_LEADS)
        return gate * sn4 + correction
