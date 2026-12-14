"""Encoder-decoder Transformer forecaster over 100 ms tokens."""

from __future__ import annotations

import torch
from torch import nn

from src.models.cnn_lstm import N_LEADS


class Transformer(nn.Module):
    """Encoder-decoder Transformer over 100 ms tokens; one learned query per output token."""

    def __init__(
        self,
        history: int,
        horizon: int,
        token: int = 10,
        d_model: int = 128,
        heads: int = 8,
        enc_layers: int = 3,
        dec_layers: int = 2,
        ff: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        if history % token or horizon % token:
            raise ValueError("history and horizon must be multiples of the token length")
        self.horizon, self.token = horizon, token
        self.embed = nn.Linear(token * N_LEADS, d_model)
        self.position = nn.Parameter(torch.randn(history // token, d_model) * 0.02)
        self.queries = nn.Parameter(torch.randn(horizon // token, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, ff, dropout, batch_first=True, norm_first=True
        )
        encoder = nn.TransformerEncoder(
            layer, enc_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.transformer = nn.Transformer(
            d_model,
            heads,
            enc_layers,
            dec_layers,
            ff,
            dropout,
            custom_encoder=encoder,
            batch_first=True,
            norm_first=True,
        )
        self.out = nn.Linear(d_model, token * N_LEADS)

    def forward(self, history: torch.Tensor, sn4: torch.Tensor) -> torch.Tensor:
        batch, steps, leads = history.shape
        tokens = history.reshape(batch, steps // self.token, self.token * leads)
        source = self.embed(tokens) + self.position
        target = self.queries.expand(batch, -1, -1)
        return self.out(self.transformer(source, target)).view(batch, self.horizon, N_LEADS)
