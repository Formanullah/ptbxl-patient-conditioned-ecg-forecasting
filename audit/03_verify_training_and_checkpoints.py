"""Audit Step 3: Independently verify training logs, checkpoint selection,
checkpoint metadata/hashes, eval mode, and live inference vs saved val_predictions.npz.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/Users/omarfaruk/Project/ptbxl-patient-conditioned-ecg-forecasting")
OUT = ROOT / "audit/outputs/03_checkpoints.json"

snap = ROOT / "results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e"
sys.path.insert(0, str(snap))
from models import build_model  # noqa: E402

STUDY = ROOT / "results/cnn_lstm_fusion_tft_7s3s/medium"
CACHE = ROOT / "data/study_v3/dd368375948bcb74"

scaler = json.loads((CACHE / "scaler.json").read_text())
mu = np.asarray(scaler["mean"], dtype=np.float64)
sd = np.asarray(scaler["std"], dtype=np.float64)

w_tr = np.load(CACHE / "waves_train.npy", mmap_mode="r")
w_va = np.load(CACHE / "waves_val.npy", mmap_mode="r")

# Compute constant training-mean baseline normalized MSE on fold 9
y_val_phys = np.asarray(w_va[:, 700:, :], dtype=np.float64)
y_val_norm = (y_val_phys - mu) / sd
const_mean_val_mse_norm = float(np.mean(y_val_norm**2))
const_mean_val_mae_mV = float(np.mean(np.abs(y_val_phys - mu)))
const_mean_val_rmse_mV = float(np.sqrt(np.mean((y_val_phys - mu) ** 2)))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


res = {
    "constant_training_mean_val_baseline": {
        "val_mse_normalized": const_mean_val_mse_norm,
        "val_mae_mV": const_mean_val_mae_mV,
        "val_rmse_mV": const_mean_val_rmse_mV,
    },
    "runs": {},
}

meta_val = pd.read_csv(CACHE / "metadata_val.csv")
row_553 = int(np.flatnonzero(meta_val.ecg_id == 553)[0])
sample_rows = sorted(set([row_553] + np.linspace(0, len(meta_val) - 1, 25, dtype=int).tolist()))

x_sample_norm = torch.from_numpy(
    (np.asarray(w_va[sample_rows, :700, :], dtype=np.float32) - mu.astype(np.float32))
    / sd.astype(np.float32)
)

torch.set_num_threads(4)

for arch in ("cnn_lstm", "fusion_tft"):
    name = f"{arch}_P0_F0_lr0.0005_h16_e60"
    rdir = STUDY / "checkpoints" / name
    mdir = STUDY / "metrics" / name

    run_json = json.loads((rdir / "run.json").read_text())
    status_json = json.loads((rdir / "status.json").read_text())
    val_json = json.loads((mdir / "val.json").read_text())
    hist = pd.read_csv(rdir / "history.csv")

    # Find best epochs by different criteria
    tuples = list(zip(hist["val_patient_macro_mae_mV"], hist["val_rmse_mV"], strict=True))
    best_idx_macro = min(range(len(tuples)), key=lambda i: tuples[i])
    best_epoch_macro = int(hist.loc[best_idx_macro, "epoch"])
    best_epoch_mse_norm = int(hist.loc[hist["val_mse_normalized"].idxmin(), "epoch"])
    best_epoch_mae = int(hist.loc[hist["val_mae_mV"].idxmin(), "epoch"])
    best_epoch_rmse = int(hist.loc[hist["val_rmse_mV"].idxmin(), "epoch"])

    ckpt_best = torch.load(rdir / "best.pt", map_location="cpu", weights_only=True)
    ckpt_b60 = torch.load(rdir / "best_through_60.pt", map_location="cpu", weights_only=True)
    ckpt_e60 = torch.load(rdir / "epoch_60.pt", map_location="cpu", weights_only=True)

    sha_best = sha256(rdir / "best.pt")
    sha_b60 = sha256(rdir / "best_through_60.pt")
    sha_e60 = sha256(rdir / "epoch_60.pt")

    # Check if best.pt weights == epoch_60.pt weights
    weights_equal_e60 = all(
        torch.equal(ckpt_best["model"][k], ckpt_e60["model"][k]) for k in ckpt_best["model"]
    )

    # Live model reproduction in eval() mode vs saved val_predictions.npz
    model = build_model(arch, 0, 300, **run_json["config"]["model"])
    model.load_state_dict(ckpt_best["model"])
    model.eval()
    with torch.inference_mode():
        pred_norm_eval = model(x_sample_norm).numpy()
    pred_mV_eval = pred_norm_eval * sd + mu

    # Also check train() mode (dropout active) to prove eval() was used
    model.train()
    torch.manual_seed(123)
    with torch.inference_mode():
        pred_norm_train = model(x_sample_norm).numpy()
    pred_mV_train = pred_norm_train * sd + mu

    with np.load(mdir / "val_predictions.npz") as saved:
        saved_sample = saved["prediction"][sample_rows].astype(np.float64)
        saved_553 = saved["prediction"][row_553].astype(np.float64)

    max_diff_eval = float(np.max(np.abs(pred_mV_eval - saved_sample)))
    max_diff_train_mode = float(np.max(np.abs(pred_mV_train - saved_sample)))

    # Also evaluate epoch_60.pt on ECG 553
    model_60 = build_model(arch, 0, 300, **run_json["config"]["model"]).eval()
    model_60.load_state_dict(ckpt_e60["model"])
    idx_553_in_sample = sample_rows.index(row_553)
    with torch.inference_mode():
        pred_60_553 = (
            model_60(x_sample_norm[idx_553_in_sample : idx_553_in_sample + 1])[0].numpy() * sd + mu
        )

    res["runs"][arch] = {
        "epochs_completed_status": int(status_json["epochs_completed"]),
        "history_rows": int(len(hist)),
        "runtime_seconds": float(status_json["runtime_seconds"]),
        "val_json_best_epoch": int(val_json["best_epoch"]),
        "ckpt_best_epoch": int(ckpt_best["epoch"]),
        "ckpt_e60_epoch": int(ckpt_e60["epoch"]),
        "argmin_val_patient_macro_mae_epoch": best_epoch_macro,
        "argmin_val_mse_normalized_epoch": best_epoch_mse_norm,
        "argmin_val_mae_mV_epoch": best_epoch_mae,
        "argmin_val_rmse_mV_epoch": best_epoch_rmse,
        "sha256_best_pt": sha_best,
        "sha256_best_through_60_pt": sha_b60,
        "sha256_val_json": val_json["checkpoint_sha256"],
        "best_equals_best_through_60": sha_best == sha_b60,
        "best_equals_val_json_sha": sha_best == val_json["checkpoint_sha256"],
        "best_equals_epoch_60_weights": weights_equal_e60,
        "signature_matches": ckpt_best["signature"]
        == run_json["signature"]
        == val_json["run_signature"],
        "epoch1_metrics": hist.iloc[0].to_dict(),
        "best_macro_epoch_metrics": hist.iloc[best_idx_macro].to_dict(),
        "best_mse_norm_epoch_metrics": hist.loc[hist["val_mse_normalized"].idxmin()].to_dict(),
        "epoch60_metrics": hist.iloc[-1].to_dict(),
        "live_eval_max_abs_diff_vs_saved_npz_mV": max_diff_eval,
        "live_train_mode_max_abs_diff_vs_saved_npz_mV": max_diff_train_mode,
        "ecg553_best_vs_epoch60_max_abs_diff_mV": float(np.max(np.abs(saved_553 - pred_60_553))),
        "ecg553_epoch60_temporal_sd_mV": float(pred_60_553.std(axis=0, ddof=0).mean()),
        "ecg553_epoch60_mae_mV": float(np.abs(pred_60_553 - y_val_phys[row_553]).mean()),
        "ecg553_epoch60_rmse_mV": float(np.sqrt(np.mean((pred_60_553 - y_val_phys[row_553]) ** 2))),
    }

OUT.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
