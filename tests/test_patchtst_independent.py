import pytest
import torch

from src.models import build_model
from src.models.patchtst_independent import PatchTSTIndependentForecaster


def test_patchtst_independent_forecasts_expected_shape():
    model = build_model(
        "patchtst_independent",
        {
            "input_size": 3,
            "patch_len": 4,
            "stride": 2,
            "hidden": 16,
            "depth": 1,
            "nhead": 4,
            "dim_feedforward": 32,
        },
        history=16,
        horizon=5,
    )

    prediction = model(torch.randn(2, 16, 3))

    assert prediction.shape == (2, 5, 3)
    assert torch.isfinite(prediction).all()


def test_patchtst_independent_rejects_unconfigured_history_length():
    model = PatchTSTIndependentForecaster(
        input_size=3,
        seq_len=16,
        patch_len=4,
        stride=2,
        horizon=5,
        hidden=16,
        depth=1,
        nhead=4,
        dim_feedforward=32,
    )

    with pytest.raises(ValueError, match="Expected history"):
        model(torch.randn(2, 15, 3))
