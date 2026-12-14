"""Audit Step 5: Independently evaluate dataset-wide (fold 9) damping,
four baselines (constant training mean, record history mean, persistence, repeat window),
per-lead metrics, horizon-third temporal SDs, and generate diagnostic plots.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Users/omarfaruk/Project/ptbxl-patient-conditioned-ecg-forecasting")
OUT_JSON = ROOT / "audit/outputs/05_dataset_wide.json"
OUT_LEADS = ROOT / "audit/outputs/05_lead_breakdown.csv"
FIG_DIR = ROOT / "audit/figures"

STUDY = ROOT / "results/cnn_lstm_fusion_tft_7s3s/medium"
CACHE = ROOT / "data/study_v3/dd368375948bcb74"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

meta_tr = pd.read_csv(CACHE / "metadata_train.csv")
meta_va = pd.read_csv(CACHE / "metadata_val.csv")
w_tr = np.load(CACHE / "waves_train.npy", mmap_mode="r")
w_va = np.load(CACHE / "waves_val.npy", mmap_mode="r")

# Independently fit train-history mean
mean_acc = np.zeros(12, dtype=np.float64)
n_samp = 0
for i in range(0, len(w_tr), 128):
    chunk = np.asarray(w_tr[i : i + 128, :700, :], dtype=np.float64)
    mean_acc += chunk.sum(axis=(0, 1))
    n_samp += chunk.shape[0] * chunk.shape[1]
train_mean = mean_acc / n_samp

x_va_raw = np.asarray(w_va[:, :700, :], dtype=np.float64)
y_va = np.asarray(w_va[:, 700:, :], dtype=np.float64)
pids = meta_va["patient_id"].to_numpy()
eids = meta_va["ecg_id"].to_numpy()

# Four causal baselines on fold 9
baselines = {
    "const_train_mean": np.broadcast_to(train_mean, y_va.shape),
    "record_history_mean": np.broadcast_to(x_va_raw.mean(axis=1, keepdims=True), y_va.shape),
    "persistence_last_sample": np.broadcast_to(x_va_raw[:, -1:, :], y_va.shape),
    "repeat_last_3s_window": x_va_raw[:, 400:700, :],
}

actual_sd = y_va.std(axis=1, ddof=0).mean(axis=1)  # per-record lead-avg temporal SD

res = {
    "fold10_artifacts_present_in_7s3s": list(
        str(p.relative_to(ROOT))
        for p in (ROOT / "results/cnn_lstm_fusion_tft_7s3s").rglob("*test*")
    ),
    "records": int(len(y_va)),
    "unique_patients": int(len(np.unique(pids))),
    "actual_sd_summary": {
        "mean": float(actual_sd.mean()),
        "median": float(np.median(actual_sd)),
        "q1": float(np.quantile(actual_sd, 0.25)),
        "q3": float(np.quantile(actual_sd, 0.75)),
    },
    "baselines": {},
    "models": {},
    "comparisons_vs_baselines": {},
}

base_rec_metrics = {}
for bname, bpred in baselines.items():
    err = bpred - y_va
    rec_mae = np.abs(err).mean(axis=(1, 2))
    rec_mse = np.square(err).mean(axis=(1, 2))
    df_b = pd.DataFrame({"patient_id": pids, "mae": rec_mae, "mse": rec_mse})
    pat_b = df_b.groupby("patient_id", as_index=False).agg(mae=("mae", "mean"), mse=("mse", "mean"))
    pat_b["rmse"] = np.sqrt(pat_b["mse"])
    base_rec_metrics[bname] = (rec_mae, rec_mse, pat_b)
    res["baselines"][bname] = {
        "record_mae_mV": float(rec_mae.mean()),
        "record_rmse_mV": float(np.sqrt(rec_mse.mean())),
        "patient_macro_mae_mV": float(pat_b["mae"].mean()),
        "patient_macro_rmse_mV": float(pat_b["rmse"].mean()),
    }

lead_rows = []
rec_ratios_for_plot = {}
rec_maes_for_plot = {}

for arch, label in [("cnn_lstm", "CNN-LSTM"), ("fusion_tft", "TFT")]:
    name = f"{arch}_P0_F0_lr0.0005_h16_e60"
    with np.load(STUDY / "metrics" / name / "val_predictions.npz") as vp:
        assert np.array_equal(vp["ecg_id"], eids)
        assert np.array_equal(vp["target"], w_va[:, 700:, :])
        pred = vp["prediction"].astype(np.float64)

    pred_sd = pred.std(axis=1, ddof=0).mean(axis=1)
    ratio = pred_sd / actual_sd
    rec_ratios_for_plot[label] = ratio

    err = pred - y_va
    rec_mae = np.abs(err).mean(axis=(1, 2))
    rec_mse = np.square(err).mean(axis=(1, 2))
    rec_rmse = np.sqrt(rec_mse)
    rec_maes_for_plot[label] = rec_mae

    # Horizon thirds temporal SD
    sd_h1 = pred[:, :100, :].std(axis=1, ddof=0).mean(axis=1)
    sd_h2 = pred[:, 100:200, :].std(axis=1, ddof=0).mean(axis=1)
    sd_h3 = pred[:, 200:300, :].std(axis=1, ddof=0).mean(axis=1)

    df_m = pd.DataFrame(
        {
            "patient_id": pids,
            "ratio": ratio,
            "mae": rec_mae,
            "mse": rec_mse,
            "rmse": rec_rmse,
        }
    )
    pat_m = df_m.groupby("patient_id", as_index=False).agg(
        ratio=("ratio", "mean"), mae=("mae", "mean"), mse=("mse", "mean")
    )
    pat_m["rmse"] = np.sqrt(pat_m["mse"])

    def dist_stats(arr: np.ndarray) -> dict:
        q1, med, q3 = np.quantile(arr, [0.25, 0.5, 0.75])
        return {
            "mean": float(arr.mean()),
            "median": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(q3 - q1),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "pct_below_0.10": float(100 * np.mean(arr < 0.10)),
            "pct_below_0.25": float(100 * np.mean(arr < 0.25)),
            "pct_below_0.50": float(100 * np.mean(arr < 0.50)),
            "pct_below_1.00": float(100 * np.mean(arr < 1.00)),
        }

    res["models"][label] = {
        "record_sd_ratio": dist_stats(ratio),
        "patient_sd_ratio": dist_stats(pat_m["ratio"].to_numpy()),
        "record_mae_mV": float(rec_mae.mean()),
        "record_rmse_mV": float(np.sqrt(rec_mse.mean())),
        "patient_macro_mae_mV": float(pat_m["mae"].mean()),
        "patient_macro_rmse_mV": float(pat_m["rmse"].mean()),
        "median_pred_sd_0_1s_mV": float(np.median(sd_h1)),
        "median_pred_sd_1_2s_mV": float(np.median(sd_h2)),
        "median_pred_sd_2_3s_mV": float(np.median(sd_h3)),
        "median_dist_from_train_mean_mV": float(
            np.median(np.abs(pred - train_mean).mean(axis=(1, 2)))
        ),
    }

    res["comparisons_vs_baselines"][label] = {}
    for bname, (b_mae, b_mse, pat_b) in base_rec_metrics.items():
        b_rmse = np.sqrt(b_mse)
        res["comparisons_vs_baselines"][label][bname] = {
            "record_wins_mae": int(np.sum(rec_mae < b_mae)),
            "record_win_pct_mae": float(100 * np.mean(rec_mae < b_mae)),
            "record_wins_rmse": int(np.sum(rec_rmse < b_rmse)),
            "record_win_pct_rmse": float(100 * np.mean(rec_rmse < b_rmse)),
            "patient_wins_mae": int(np.sum(pat_m["mae"].to_numpy() < pat_b["mae"].to_numpy())),
            "patient_win_pct_mae": float(
                100 * np.mean(pat_m["mae"].to_numpy() < pat_b["mae"].to_numpy())
            ),
            "patient_wins_rmse": int(np.sum(pat_m["rmse"].to_numpy() < pat_b["rmse"].to_numpy())),
            "patient_win_pct_rmse": float(
                100 * np.mean(pat_m["rmse"].to_numpy() < pat_b["rmse"].to_numpy())
            ),
        }

    # Per-lead breakdown
    base_const = baselines["const_train_mean"]
    for j, lead in enumerate(LEADS):
        act_l_sd = y_va[:, :, j].std(axis=1, ddof=0)
        prd_l_sd = pred[:, :, j].std(axis=1, ddof=0)
        ratio_l = prd_l_sd / np.where(act_l_sd > 1e-12, act_l_sd, np.nan)
        lead_rows.append(
            {
                "model": label,
                "lead": lead,
                "mae_mV": float(np.abs(err[:, :, j]).mean()),
                "rmse_mV": float(np.sqrt(np.mean(err[:, :, j] ** 2))),
                "const_mean_mae_mV": float(np.abs(base_const[:, :, j] - y_va[:, :, j]).mean()),
                "const_mean_rmse_mV": float(
                    np.sqrt(np.mean((base_const[:, :, j] - y_va[:, :, j]) ** 2))
                ),
                "median_actual_sd_mV": float(np.nanmedian(act_l_sd)),
                "median_pred_sd_mV": float(np.nanmedian(prd_l_sd)),
                "median_sd_ratio": float(np.nanmedian(ratio_l)),
            }
        )

lead_df = pd.DataFrame(lead_rows)
lead_df.to_csv(OUT_LEADS, index=False)

# Cross-check against existing validation_damping/summary.csv
existing_summary = pd.read_csv(ROOT / "reports/explainability/validation_damping/summary.csv")
res["matches_existing_validation_damping_summary"] = {}
for _, row in existing_summary.iterrows():
    u, m = row["unit"], row["model"]
    if u == "record":
        diff_med = abs(row["median"] - res["models"][m]["record_sd_ratio"]["median"])
        diff_mae = abs(row["model_mae"] - res["models"][m]["record_mae_mV"])
        diff_win = abs(
            row["wins_mae"]
            - res["comparisons_vs_baselines"][m]["const_train_mean"]["record_wins_mae"]
        )
    else:
        diff_med = abs(row["median"] - res["models"][m]["patient_sd_ratio"]["median"])
        diff_mae = abs(row["model_mae"] - res["models"][m]["patient_macro_mae_mV"])
        diff_win = abs(
            row["wins_mae"]
            - res["comparisons_vs_baselines"][m]["const_train_mean"]["patient_wins_mae"]
        )
    res["matches_existing_validation_damping_summary"][f"{u}_{m}"] = {
        "median_ratio_abs_diff": float(diff_med),
        "mae_abs_diff": float(diff_mae),
        "wins_diff": int(diff_win),
    }

OUT_JSON.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

# ---------------------------------------------------------------------------
# Audit Plots
# ---------------------------------------------------------------------------
# Plot 1: Training curves (60 epochs) for CNN-LSTM and TFT
h_cnn = pd.read_csv(STUDY / "checkpoints/cnn_lstm_P0_F0_lr0.0005_h16_e60/history.csv")
h_tft = pd.read_csv(STUDY / "checkpoints/fusion_tft_P0_F0_lr0.0005_h16_e60/history.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
for ax, h, title, be_macro, be_mse in [
    (axes[0], h_cnn, "CNN-LSTM (hidden=16, 1,500 train pts)", 5, 13),
    (axes[1], h_tft, "FusionTFT (hidden=16, 1,500 train pts)", 38, 55),
]:
    ax.plot(
        h["epoch"], h["train_mse_normalized"], label="Train MSE (norm)", color="#1f77b4", lw=1.6
    )
    ax.plot(h["epoch"], h["val_mse_normalized"], label="Val MSE (norm)", color="#d62728", lw=1.6)
    ax.axhline(
        res["baselines"]["const_train_mean"]["record_rmse_mV"] ** 0 + 1.0744210718828693 - 1.0,
        ls=":",
        color="0.4",
        label="Const-mean val MSE (1.074)",
    )
    ax.axvline(
        be_macro, ls="--", color="#2ca02c", lw=1.2, label=f"Selected ep {be_macro} (macro MAE)"
    )
    ax.axvline(be_mse, ls="-.", color="#9467bd", lw=1.2, label=f"Min val MSE ep {be_mse}")
    ax.set_title(title, fontsize=10.5, weight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized MSE")
    ax.set_ylim(0.83, 1.12)
    ax.legend(fontsize=8, frameon=False)
fig.suptitle(
    "Audit Fig 1: 60-Epoch Training vs Validation Curves (7s->3s Medium Study)", weight="bold"
)
fig.savefig(FIG_DIR / "01_training_curves_60epoch.png", dpi=200)
plt.close(fig)

# Plot 2: Fold-9 SD ratio distributions and MAE vs baselines
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
bins = np.linspace(0, 0.6, 50)
axes[0].hist(
    rec_ratios_for_plot["CNN-LSTM"],
    bins=bins,
    alpha=0.65,
    label="CNN-LSTM (med 0.105)",
    color="#225d87",
)
axes[0].hist(
    rec_ratios_for_plot["TFT"], bins=bins, alpha=0.65, label="TFT (med 0.050)", color="#a64b22"
)
axes[0].axvline(1.0, color="black", ls=":", label="Actual SD (1.0)")
axes[0].set_xlabel("Predicted / Actual Temporal SD Ratio")
axes[0].set_ylabel("Fold-9 ECGs (n = 2,183)")
axes[0].set_title("Dataset-Wide Temporal SD Retention")
axes[0].legend(fontsize=8.5, frameon=False)

b_labels = [
    "Const Train\nMean",
    "Rec Hist\nMean",
    "Persistence\n(Last Sample)",
    "Repeat 3s\nWindow",
    "CNN-LSTM\n(ep 5)",
    "TFT\n(ep 38)",
]
b_vals = [
    res["baselines"]["const_train_mean"]["record_mae_mV"],
    res["baselines"]["record_history_mean"]["record_mae_mV"],
    res["baselines"]["persistence_last_sample"]["record_mae_mV"],
    res["baselines"]["repeat_last_3s_window"]["record_mae_mV"],
    res["models"]["CNN-LSTM"]["record_mae_mV"],
    res["models"]["TFT"]["record_mae_mV"],
]
colors = ["0.55", "0.55", "0.55", "0.55", "#225d87", "#a64b22"]
bars = axes[1].bar(b_labels, b_vals, color=colors)
axes[1].set_ylabel("Fold-9 Record MAE (mV)")
axes[1].set_title("Fold-9 MAE vs Causal Baselines")
axes[1].tick_params(axis="x", labelsize=8)
for b, v in zip(bars, b_vals, strict=True):
    axes[1].text(
        b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5
    )
axes[1].set_ylim(0, max(b_vals) * 1.15)
fig.suptitle(
    "Audit Fig 2: Fold-9 Damping & Baseline Comparison (2,183 ECGs / 1,942 Patients)", weight="bold"
)
fig.savefig(FIG_DIR / "02_validation_damping_distributions.png", dpi=200)
plt.close(fig)

# Plot 3: Per-lead SD ratio and MAE
fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True, layout="constrained")
x_idx = np.arange(12)
w = 0.28
cnn_df = lead_df[lead_df.model == "CNN-LSTM"].set_index("lead").loc[LEADS]
tft_df = lead_df[lead_df.model == "TFT"].set_index("lead").loc[LEADS]

axes[0].bar(x_idx - w / 2, cnn_df["median_sd_ratio"], width=w, label="CNN-LSTM", color="#225d87")
axes[0].bar(x_idx + w / 2, tft_df["median_sd_ratio"], width=w, label="TFT", color="#a64b22")
axes[0].set_ylabel("Median SD Ratio")
axes[0].set_title("Per-Lead Temporal SD Retention Across Fold 9")
axes[0].legend(fontsize=8.5, frameon=False)

axes[1].bar(x_idx - w, cnn_df["const_mean_mae_mV"], width=w, label="Const Train Mean", color="0.6")
axes[1].bar(x_idx, cnn_df["mae_mV"], width=w, label="CNN-LSTM", color="#225d87")
axes[1].bar(x_idx + w, tft_df["mae_mV"], width=w, label="TFT", color="#a64b22")
axes[1].set_ylabel("MAE (mV)")
axes[1].set_xticks(x_idx, LEADS)
axes[1].set_title("Per-Lead MAE Across Fold 9")
axes[1].legend(fontsize=8.5, frameon=False)
fig.suptitle("Audit Fig 3: Per-Lead Damping & Accuracy Breakdown (Fold 9)", weight="bold")
fig.savefig(FIG_DIR / "03_per_lead_damping_and_mae.png", dpi=200)
plt.close(fig)
