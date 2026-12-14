"""Channel-independent patch Transformer for multi-lead ECG forecasting."""

import torch
from torch import nn


class PatchTSTIndependentForecaster(nn.Module):
    """Forecast each lead independently with a shared patch Transformer.

    Static inputs and the shared ``head_width``/``static_embedding`` settings
    are accepted for API compatibility but not used by this architecture.
    """

    def __init__(
        self,
        static_dim=0,
        horizon=300,
        hidden=128,
        depth=3,
        dropout=0.1,
        head_width=None,
        static_embedding=None,
        input_size=12,
        seq_len=700,
        patch_len=50,
        stride=25,
        d_model=None,
        nhead=4,
        num_encoder_layers=None,
        dim_feedforward=256,
    ):
        super().__init__()
        d_model = hidden if d_model is None else d_model
        num_encoder_layers = depth if num_encoder_layers is None else num_encoder_layers
        if (
            min(
                input_size,
                seq_len,
                patch_len,
                stride,
                horizon,
                d_model,
                nhead,
                num_encoder_layers,
                dim_feedforward,
            )
            < 1
        ):
            raise ValueError("Model dimensions and patch parameters must be positive")
        if patch_len > seq_len:
            raise ValueError("patch_len cannot exceed seq_len")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.input_size = input_size
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.horizon = horizon
        self.num_patches = (seq_len - patch_len) // stride + 1

        self.patch_embedding = nn.Linear(patch_len, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )
        self.head = nn.Linear(self.num_patches * d_model, horizon)

    def forward(self, history, static=None):
        if (
            history.ndim != 3
            or history.shape[1] != self.seq_len
            or history.shape[2] != self.input_size
        ):
            raise ValueError(
                f"Expected history [batch, {self.seq_len}, {self.input_size}], "
                f"got {tuple(history.shape)}"
            )

        batch = history.shape[0]
        per_lead = history.transpose(1, 2).reshape(batch * self.input_size, self.seq_len)
        patches = per_lead.unfold(1, self.patch_len, self.stride)
        tokens = self.patch_embedding(patches) + self.position_embedding
        tokens = self.dropout(tokens)
        encoded = self.encoder(tokens)

        forecast = self.head(encoded.reshape(batch * self.input_size, -1))
        return forecast.reshape(batch, self.input_size, self.horizon).transpose(1, 2)

    def count_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
