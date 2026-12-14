import pytest
import torch

from src.models import MODEL_NAMES, SN4CNNLSTM, build_model

HISTORY, HORIZON = 700, 290
SMALL = {
    "cnn_lstm": {"width": 8, "hidden": 16, "layers": 1},
    "gated": {"width": 8, "hidden": 16, "layers": 1},
    "additive": {"width": 8, "hidden": 16, "layers": 1},
    "transformer": {"d_model": 16, "heads": 2, "enc_layers": 1, "dec_layers": 1, "ff": 32},
    "patchtst_independent": {"hidden": 8, "depth": 1, "dim_feedforward": 16},
    "tft_temporal": {"hidden": 8, "depth": 1, "head_width": 8},
}


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_output_shape(name):
    model = build_model(name, SMALL[name], HISTORY, HORIZON)
    out = model(torch.randn(3, HISTORY, 12), torch.randn(3, HORIZON, 12))
    assert out.shape == (3, HORIZON, 12)


def test_additive_without_correction_returns_sn4():
    model = SN4CNNLSTM(HORIZON, width=8, hidden=16, layers=1, use_gate=False)
    torch.nn.init.zeros_(model.body.head.weight)
    torch.nn.init.zeros_(model.body.head.bias)
    sn4 = torch.randn(2, HORIZON, 12)
    torch.testing.assert_close(model(torch.randn(2, HISTORY, 12), sn4), sn4)


def test_plain_models_ignore_sn4():
    model = build_model("cnn_lstm", SMALL["cnn_lstm"], HISTORY, HORIZON).eval()
    history = torch.randn(2, HISTORY, 12)
    a = model(history, torch.zeros(2, HORIZON, 12))
    b = model(history, torch.ones(2, HORIZON, 12))
    torch.testing.assert_close(a, b)


def test_unknown_model():
    with pytest.raises(ValueError, match="unknown model"):
        build_model("tft", {}, HISTORY, HORIZON)
