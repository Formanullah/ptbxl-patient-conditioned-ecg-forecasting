"""Audit Step 1: Independently verify model architectures, tensor dimensions,
static conditioning behavior, loss functions, and contrastive learning activity.
"""

import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path("/Users/omarfaruk/Project/ptbxl-patient-conditioned-ecg-forecasting")
OUT = ROOT / "audit/outputs/01_architectures.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

torch.manual_seed(0)
results = {"study_7s3s": {}, "legacy_300_150": {}, "main_phase0_19": {}}

# ---------------------------------------------------------------------------
# 1. 7s-to-3s Explainability Study Models
# ---------------------------------------------------------------------------
snap = ROOT / "results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e"
sys.path.insert(0, str(snap))
from models import build_model as build_v3  # noqa: E402
from models.tft import TFTForecaster  # noqa: E402

x_v3 = torch.randn(2, 700, 12)
s1_4 = torch.tensor([[1.0, 0.0, 0.5, 0.0], [-0.5, 1.0, 1.0, 0.0]])
s2_4 = torch.tensor([[-2.0, 1.0, 0.0, 1.0], [2.5, 0.0, 0.0, 1.0]])
s1_10 = torch.randn(2, 10)
s2_10 = torch.randn(2, 10) + 3.0

# Verify CNN-LSTM F0, F1 (static_dim=4), F2 (static_dim=10)
for tag, sdim, s_a, s_b in [
    ("F0", 0, None, None),
    ("F1_demo", 4, s1_4, s2_4),
    ("F2_hist", 10, s1_10, s2_10),
]:
    m = build_v3(
        "cnn_lstm",
        static_dim=sdim,
        horizon=300,
        hidden=16,
        depth=1,
        dropout=0.2,
        head_width=128,
        static_embedding=16,
    ).eval()
    params = sum(p.numel() for p in m.parameters())
    cnn_params = sum(p.numel() for p in m.convolutions.parameters())
    lstm_params = sum(p.numel() for p in m.lstm.parameters())
    head_params = sum(p.numel() for p in m.head.parameters())
    head_last_params = sum(p.numel() for p in m.head[-1].parameters())
    static_params = sum(p.numel() for p in m.static.parameters()) if m.static is not None else 0
    with torch.no_grad():
        # Trace intermediate shapes
        h_in = x_v3
        if m.static is not None:
            emb = m.static(s_a)[:, None, :].expand(-1, h_in.shape[1], -1)
            h_cat = torch.cat((h_in, emb), dim=-1)
        else:
            h_cat = h_in
        conv_out = m.convolutions(h_cat.transpose(1, 2)).transpose(1, 2)
        _, (hn, _) = m.lstm(conv_out)
        y1 = m(x_v3, s_a)
        y2 = m(x_v3, s_b) if s_b is not None else y1
        static_diff = float((y1 - y2).abs().max().item()) if s_b is not None else 0.0
    results["study_7s3s"][f"cnn_lstm_{tag}"] = {
        "total_params": params,
        "cnn_params": cnn_params,
        "lstm_params": lstm_params,
        "head_params": head_params,
        "head_final_linear_params": head_last_params,
        "head_final_linear_pct": round(100 * head_last_params / params, 2),
        "static_params": static_params,
        "input_shape": list(x_v3.shape),
        "concat_shape": list(h_cat.shape),
        "conv_out_shape": list(conv_out.shape),
        "lstm_last_hidden_shape": list(hn[-1].shape),
        "output_shape": list(y1.shape),
        "static_max_abs_diff": static_diff,
        "static_influences_output": static_diff > 1e-6,
    }

# Verify LSTM in 7s3s
for tag, sdim, s_a, s_b in [("F0", 0, None, None), ("F2_hist", 10, s1_10, s2_10)]:
    m = build_v3(
        "lstm",
        static_dim=sdim,
        horizon=300,
        hidden=16,
        depth=1,
        dropout=0.2,
        head_width=128,
        static_embedding=16,
    ).eval()
    with torch.no_grad():
        y1 = m(x_v3, s_a)
        y2 = m(x_v3, s_b) if s_b is not None else y1
        static_diff = float((y1 - y2).abs().max().item()) if s_b is not None else 0.0
    results["study_7s3s"][f"lstm_{tag}"] = {
        "total_params": sum(p.numel() for p in m.parameters()),
        "output_shape": list(y1.shape),
        "static_max_abs_diff": static_diff,
        "static_influences_output": static_diff > 1e-6,
    }

# Verify FusionTFT F0
ftft = build_v3("fusion_tft", static_dim=0, horizon=300, hidden=16, depth=1, dropout=0.2).eval()
with torch.no_grad():
    y_ftft = ftft(x_v3)
    net_out = ftft.network_output(x_v3)
try:
    build_v3("fusion_tft", static_dim=4, horizon=300, hidden=16, depth=1, dropout=0.2)
    ftft_rejects_static = False
except ValueError as exc:
    ftft_rejects_static = str(exc)

results["study_7s3s"]["fusion_tft_F0"] = {
    "total_params": sum(p.numel() for p in ftft.parameters()),
    "output_shape": list(y_ftft.shape),
    "network_loss_object": type(ftft.network.loss).__name__,
    "network_loss_sublosses": [type(loss).__name__ for loss in ftft.network.loss.metrics],
    "encoder_attention_shape": list(net_out["encoder_attention"].shape),
    "encoder_variables_shape": list(net_out["encoder_variables"].shape),
    "rejects_static_dim_gt_0": ftft_rejects_static,
}

# Verify custom TFTForecaster in models/tft.py (static ignored bug!)
custom_tft = TFTForecaster(
    static_dim=10, horizon=300, hidden=16, depth=1, dropout=0.2, head_width=128
).eval()
with torch.no_grad():
    yt1 = custom_tft(x_v3, s1_10)
    yt2 = custom_tft(x_v3, s2_10)
results["study_7s3s"]["custom_tft_bug_check"] = {
    "total_params": sum(p.numel() for p in custom_tft.parameters()),
    "output_shape": list(yt1.shape),
    "static_dim_passed": 10,
    "static_max_abs_diff": float((yt1 - yt2).abs().max().item()),
    "silently_ignores_static": float((yt1 - yt2).abs().max().item()) == 0.0,
}

# Check shadowed models.py
shadowed_path = snap / "models.py"
results["study_7s3s"]["shadowed_models_py_exists"] = shadowed_path.exists()
sys.path.pop(0)

# ---------------------------------------------------------------------------
# 2. Legacy 300-to-150 @ 500 Hz Models & Contrastive Loss
# ---------------------------------------------------------------------------
leg_path = ROOT / "archive/legacy_2ad3e68/src"
spec = importlib.util.spec_from_file_location("legacy_models", leg_path / "models.py")
leg_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leg_mod)

x_leg = torch.randn(4, 12, 300)
s_leg_4_a = torch.randn(4, 4)
s_leg_4_b = s_leg_4_a + 2.0
s_leg_10_a = torch.randn(4, 10)
s_leg_10_b = s_leg_10_a + 2.0

for arch in ("lstm", "cnn_lstm"):
    for vname, sdim, sa, sb in [
        ("ecg_only", 0, None, None),
        ("demographics", 4, s_leg_4_a, s_leg_4_b),
        ("patient_history", 10, s_leg_10_a, s_leg_10_b),
    ]:
        for fusion in ("late", "early"):
            if sdim == 0 and fusion == "early":
                continue
            m = leg_mod.Forecaster(
                arch,
                static_dim=sdim,
                horizon=150,
                hidden=128,
                depth=2,
                dropout=0.2,
                static_embedding=32,
                fusion=fusion,
            ).eval()
            total_p = sum(p.numel() for p in m.parameters())
            proj_p = sum(p.numel() for n, p in m.named_parameters() if n.startswith("projector."))
            with torch.no_grad():
                y1 = m(x_leg, sa)
                y2 = m(x_leg, sb) if sb is not None else y1
                diff = float((y1 - y2).abs().max().item()) if sb is not None else 0.0
            results["legacy_300_150"][f"{arch}_{vname}_{fusion}"] = {
                "total_params": total_p,
                "projector_params": proj_p,
                "active_params_without_contrastive": total_p - proj_p,
                "output_shape": list(y1.shape),
                "static_max_abs_diff": diff,
                "static_influences_output": diff > 1e-6,
            }

# Contrastive active gradient test
m_con = leg_mod.Forecaster(
    "cnn_lstm",
    static_dim=10,
    horizon=150,
    hidden=128,
    depth=2,
    dropout=0.2,
    static_embedding=32,
    fusion="late",
).train()
aug_cfg = {"gain_min": 0.95, "gain_max": 1.05, "jitter_std": 0.01}
a = m_con.project(leg_mod.augment(x_leg, aug_cfg))
b = m_con.project(leg_mod.augment(x_leg, aug_cfg))
aux_diff_patients, anchors_diff = leg_mod.nt_xent(
    a, b, torch.tensor([101, 102, 103, 104]), temperature=0.1
)
m_con.zero_grad()
aux_diff_patients.backward()
proj_grad_norm = float(m_con.projector[0].weight.grad.norm().item())
rnn_grad_norm = float(m_con.rnn.weight_ih_l0.grad.norm().item())
static_grad_none = m_con.static_net[0].weight.grad is None

aux_same_patients, anchors_same = leg_mod.nt_xent(
    a.detach(), b.detach(), torch.tensor([101, 101, 101, 101]), temperature=0.1
)

results["legacy_300_150"]["contrastive_nt_xent_test"] = {
    "distinct_patients_loss": float(aux_diff_patients.item()),
    "distinct_patients_valid_anchors": anchors_diff,
    "projector_grad_norm": proj_grad_norm,
    "rnn_grad_norm": rnn_grad_norm,
    "static_net_excluded_from_contrastive": static_grad_none,
    "same_patient_only_loss": float(aux_same_patients.item()),
    "same_patient_only_valid_anchors": anchors_same,
}

# ---------------------------------------------------------------------------
# 3. Main Phase 0-19 Models (src/ptbxl_forecast/models/)
# ---------------------------------------------------------------------------
sys.path.insert(0, str(ROOT / "src"))
from ptbxl_forecast.models import (  # noqa: E402
    CNNForecaster,
    GatedBaselineCNNLSTM,
    PatchTSTForecaster,
    TransformerForecaster,
)
from ptbxl_forecast.models import CNNLSTMForecaster as MainCNNLSTM  # noqa: E402
from ptbxl_forecast.models import LSTMForecaster as MainLSTM  # noqa: E402

x_main = torch.randn(2, 700, 24)
x_gated = torch.randn(2, 700, 36)
for name, cls, kwargs, inp in [
    (
        "cnn",
        CNNForecaster,
        {"in_channels": 24, "out_leads": 12, "horizon": 290, "width": 64},
        x_main,
    ),
    (
        "lstm",
        MainLSTM,
        {"in_channels": 24, "out_leads": 12, "horizon": 290, "hidden": 64, "layers": 1},
        x_main,
    ),
    (
        "cnn_lstm_L1",
        MainCNNLSTM,
        {
            "in_channels": 24,
            "out_leads": 12,
            "horizon": 290,
            "width": 64,
            "hidden": 128,
            "layers": 2,
        },
        x_main,
    ),
    (
        "gated_cnn_lstm_h128",
        GatedBaselineCNNLSTM,
        {
            "in_channels": 24,
            "out_leads": 12,
            "horizon": 290,
            "width": 64,
            "hidden": 128,
            "layers": 2,
        },
        x_gated,
    ),
    (
        "gated_cnn_lstm_h256",
        GatedBaselineCNNLSTM,
        {
            "in_channels": 24,
            "out_leads": 12,
            "horizon": 290,
            "width": 64,
            "hidden": 256,
            "layers": 2,
        },
        x_gated,
    ),
    (
        "patchtst",
        PatchTSTForecaster,
        {"in_channels": 24, "out_leads": 12, "horizon": 290, "history": 700},
        x_main,
    ),
    (
        "transformer",
        TransformerForecaster,
        {"in_channels": 24, "out_leads": 12, "horizon": 290, "history": 700},
        x_main,
    ),
]:
    m = cls(**kwargs).eval()
    with torch.no_grad():
        y = m(inp)
    results["main_phase0_19"][name] = {
        "total_params": sum(p.numel() for p in m.parameters()),
        "input_shape": list(inp.shape),
        "output_shape": list(y.shape),
        "accepts_static": False,
    }

OUT.write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
