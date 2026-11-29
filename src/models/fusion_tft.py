"""Adapt PyTorch Forecasting's TFT to standardized twelve-lead point forecasting."""

import torch
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.data import MultiNormalizer, TorchNormalizer
from pytorch_forecasting.metrics import MAE, MultiLoss
from torch import nn

from config import LEADS


class FusionTFTForecaster(nn.Module):
    def __init__(self, static_dim=0, horizon=300, hidden=16, depth=1, dropout=0.2, **kwargs):
        super().__init__()
        if static_dim:
            raise ValueError("The paired TFT experiment uses ECG-only history (F0)")
        self.horizon = horizon
        self.network = TemporalFusionTransformer(
            hidden_size=hidden,
            lstm_layers=depth,
            dropout=dropout,
            attention_head_size=2,
            time_varying_reals_encoder=LEADS,
            time_varying_reals_decoder=["forecast_time"],
            x_reals=[*LEADS, "forecast_time"],
            max_encoder_length=700,
            output_size=[1] * len(LEADS),
            loss=MultiLoss([MAE() for _ in LEADS]),
            output_transformer=MultiNormalizer(
                [TorchNormalizer(method="identity", center=False) for _ in LEADS]
            ),
        )

    def network_output(self, history):
        batch, steps, leads = history.shape
        if leads != len(LEADS):
            raise ValueError("Expected twelve ECG leads")
        # Decoder receives only the known forecast offset. ECG slots are placeholders.
        offsets = torch.arange(self.horizon, device=history.device, dtype=history.dtype)
        offsets = (offsets / steps).expand(batch, self.horizon).unsqueeze(-1)
        scale = history.new_tensor([0.0, 1.0]).expand(batch, 2)
        return self.network(
            {
                "encoder_cont": torch.cat([history, history.new_zeros(batch, steps, 1)], dim=-1),
                "decoder_cont": torch.cat(
                    [history.new_zeros(batch, self.horizon, leads), offsets], -1
                ),
                "encoder_cat": history.new_empty(batch, steps, 0, dtype=torch.long),
                "decoder_cat": history.new_empty(batch, self.horizon, 0, dtype=torch.long),
                "encoder_lengths": history.new_full((batch,), steps, dtype=torch.long),
                "decoder_lengths": history.new_full((batch,), self.horizon, dtype=torch.long),
                "target_scale": [scale] * leads,
            }
        )

    def forward(self, history, static=None):
        return torch.cat(self.network_output(history)["prediction"], dim=-1)
