"""Audit Step 4: Scratch-built temporal occlusion on ECG 553, independent
recalculation of Section 6 & 7 tables, full patient-level recurrence aggregation
from saved record_maps/*.npz, and damping mechanism diagnostics.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

ROOT = Path("/Users/omarfaruk/Project/ptbxl-patient-conditioned-ecg-forecasting")
OUT_JSON = ROOT / "audit/outputs/04_ecg553_occlusion.json"

snap = ROOT / "results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e"
sys.path.insert(0, str(snap))
from models import build_model  # noqa: E402

STUDY = ROOT / "results/cnn_lstm_fusion_tft_7s3s/medium"
PILOT_STUDY = ROOT / "results/cnn_lstm_fusion_tft_7s3s/pilot"
CACHE = ROOT / "data/study_v3/dd368375948bcb74"
REPORT_DIR = ROOT / "reports/explainability/ecg_553_60epoch"

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
STARTS = np.arange(0, 700, 10)

# Independently fit train mean/std from waves_train.npy[:, :700, :]
w_tr = np.load(CACHE / "waves_train.npy", mmap_mode="r")
mean_acc = np.zeros(12, dtype=np.float64)
sq_acc = np.zeros(12, dtype=np.float64)
n_samp = 0
for i in range(0, len(w_tr), 128):
    chunk = np.asarray(w_tr[i : i + 128, :700, :], dtype=np.float64)
    mean_acc += chunk.sum(axis=(0, 1))
    sq_acc += np.square(chunk).sum(axis=(0, 1))
    n_samp += chunk.shape[0] * chunk.shape[1]
train_mean = mean_acc / n_samp
train_std = np.sqrt(np.maximum(sq_acc / n_samp - train_mean**2, 0.0))

meta_val = pd.read_csv(CACHE / "metadata_val.csv")
row_553 = int(np.flatnonzero(meta_val.ecg_id == 553)[0])
rec_553 = meta_val.iloc[row_553]
pid_553 = int(rec_553.patient_id)

# Read raw ECG 553 directly from PTB-XL WFDB 100 Hz file
raw_553, fields_553 = wfdb.rdsamp(str(ROOT / "PTB-XL" / rec_553.filename_lr))
raw_553 = raw_553.astype(np.float32)
x_553_raw = raw_553[:700, :]
y_553_true = raw_553[700:, :].astype(np.float64)
x_553_std = ((x_553_raw.astype(np.float64) - train_mean) / train_std).astype(np.float32)
x_tensor = torch.from_numpy(x_553_std)

# Also check 500 Hz vs 100 Hz on ECG 553 end-of-record artifact (last 10 samples at 100 Hz)
hr_path = (
    ROOT
    / "PTB-XL"
    / str(rec_553.filename_lr).replace("records100", "records500").replace("_lr", "_hr")
)
hr_553, _ = wfdb.rdsamp(str(hr_path))
hr_decimated = hr_553[::5, :]  # simple 5x stride comparison
end10_diff_max = float(np.max(np.abs(raw_553[990:, :] - hr_decimated[990:, :])))
body_diff_max = float(np.max(np.abs(raw_553[:990, :] - hr_decimated[:990, :])))

torch.set_num_threads(4)
res = {
    "ecg_553_end10_vs_500hz_stride5_max_diff_mV": end10_diff_max,
    "ecg_553_first990_vs_500hz_stride5_max_diff_mV": body_diff_max,
    "occlusion": {},
    "patient_recurrence": {},
    "ecg_553_forecast_stats": {},
    "damping_diagnostics": {},
}

# Baselines on ECG 553
baselines_553 = {
    "const_train_mean": np.broadcast_to(train_mean, (300, 12)),
    "record_history_mean": np.broadcast_to(
        x_553_raw.astype(np.float64).mean(axis=0, keepdims=True), (300, 12)
    ),
    "persistence_last_sample": np.broadcast_to(x_553_raw[-1:, :].astype(np.float64), (300, 12)),
    "repeat_last_3s_window": x_553_raw[400:700, :].astype(np.float64),
}
res["ecg_553_baselines"] = {
    bname: {
        "mae_mV": float(np.abs(bpred - y_553_true).mean()),
        "rmse_mV": float(np.sqrt(np.mean((bpred - y_553_true) ** 2))),
        "temporal_sd_mV": float(bpred.std(axis=0, ddof=0).mean()),
    }
    for bname, bpred in baselines_553.items()
}


def waveform_stats(arr: np.ndarray, truth: np.ndarray, mu: np.ndarray) -> dict:
    # arr shape (300, 12)
    return {
        "lead_avg_var_pop_mV2": float(arr.var(axis=0, ddof=0).mean()),
        "lead_avg_var_sample_mV2": float(arr.var(axis=0, ddof=1).mean()),
        "lead_avg_sd_pop_mV": float(arr.std(axis=0, ddof=0).mean()),
        "lead_avg_sd_sample_mV": float(arr.std(axis=0, ddof=1).mean()),
        "lead_avg_ptp_mV": float(np.ptp(arr, axis=0).mean()),
        "pooled_var_mV2": float(arr.var(ddof=0)),
        "pooled_sd_mV": float(arr.std(ddof=0)),
        "mae_mV": float(np.abs(arr - truth).mean()),
        "rmse_mV": float(np.sqrt(np.mean((arr - truth) ** 2))),
        "mae_from_train_mean_mV": float(np.abs(arr - mu).mean()),
        "max_lead_mean_offset_from_train_mean_mV": float(np.abs(arr.mean(axis=0) - mu).max()),
        "sd_0_1s_mV": float(arr[:100].std(axis=0, ddof=0).mean()),
        "sd_1_2s_mV": float(arr[100:200].std(axis=0, ddof=0).mean()),
        "sd_2_3s_mV": float(arr[200:300].std(axis=0, ddof=0).mean()),
    }


res["ecg_553_forecast_stats"]["Actual"] = waveform_stats(y_553_true, y_553_true, train_mean)

(comp_dir,) = (STUDY / "comparison").iterdir()
patient_peaks_csv = pd.read_csv(comp_dir / "patient_peaks.csv")
pilot_occ_csv = pd.read_csv(next((PILOT_STUDY / "explanations").glob("*/ecg_553/occlusion.csv")))
pilot_rec_csv = pd.read_csv(next((PILOT_STUDY / "comparison").iterdir()) / "recurrence.csv")
med_rec_csv = pd.read_csv(comp_dir / "recurrence.csv")

for arch, label in [("cnn_lstm", "CNN-LSTM"), ("fusion_tft", "TFT")]:
    name = f"{arch}_P0_F0_lr0.0005_h16_e60"
    rdir = STUDY / "checkpoints" / name
    mdir = STUDY / "metrics" / name
    run_json = json.loads((rdir / "run.json").read_text())

    ckpt_best = torch.load(rdir / "best.pt", map_location="cpu", weights_only=True)
    ckpt_b60 = torch.load(rdir / "best_through_60.pt", map_location="cpu", weights_only=True)
    best_tensors_equal_b60 = all(
        torch.equal(ckpt_best["model"][k], ckpt_b60["model"][k]) for k in ckpt_best["model"]
    )

    model = build_model(arch, 0, 300, **run_json["config"]["model"]).eval()
    model.load_state_dict(ckpt_best["model"])

    with torch.inference_mode():
        base_std = model(x_tensor[None])[0].numpy().astype(np.float64)
    base_mV = base_std * train_std + train_mean

    with np.load(mdir / "val_predictions.npz") as vp:
        saved_pred_553 = vp["prediction"][row_553].astype(np.float64)
        all_preds = vp["prediction"].astype(np.float64)

    # Scratch temporal occlusion (12 x 70 masks), checking single-lead
    # single-interval mask isolation.
    sens_mV = np.zeros((12, 70), dtype=np.float64)
    sens_via_norm_diff_mV = np.zeros((12, 70), dtype=np.float64)
    lead_violation_max_mV = 0.0

    with torch.inference_mode():
        for l_idx in range(12):
            for j_idx, start in enumerate(STARTS):
                masked = x_tensor.clone()
                fill_val = 0.0 if start == 0 else float(x_tensor[start - 10 : start, l_idx].mean())
                masked[start : start + 10, l_idx] = fill_val

                # Verify ONLY [start:start+10, l_idx] was touched
                diff_mask = (masked != x_tensor).numpy()
                outside = diff_mask.copy()
                outside[start : start + 10, l_idx] = False
                assert not outside.any(), f"Unintended input modification at ({l_idx}, {start})"

                # Measure physical lead-relation violation when masking a limb lead.
                if l_idx in (0, 1, 2, 3, 4, 5):
                    m_phys = (
                        masked[start : start + 10, :6].numpy().astype(np.float64) * train_std[:6]
                        + train_mean[:6]
                    )
                    i_v, ii_v = m_phys[:, 0], m_phys[:, 1]
                    rels = [
                        m_phys[:, 2] - (ii_v - i_v),
                        m_phys[:, 3] - (-(i_v + ii_v) / 2),
                        m_phys[:, 4] - (i_v - ii_v / 2),
                        m_phys[:, 5] - (ii_v - i_v / 2),
                    ]
                    lead_violation_max_mV = max(
                        lead_violation_max_mV, max(float(np.abs(r).max()) for r in rels)
                    )

                pred_m_std = model(masked[None])[0].numpy().astype(np.float64)
                pred_m_mV = pred_m_std * train_std + train_mean
                sens_mV[l_idx, j_idx] = float(np.abs(pred_m_mV - base_mV).mean())
                sens_via_norm_diff_mV[l_idx, j_idx] = float(
                    np.abs((pred_m_std - base_std) * train_std).mean()
                )

    # Compare against saved CSV and saved 553.npz
    csv_mat = pd.read_csv(REPORT_DIR / f"{arch}_sensitivity_mV.csv", index_col=0).to_numpy()
    (saved_map_dir,) = (comp_dir / "record_maps" / arch).iterdir()
    with np.load(saved_map_dir / "553.npz") as sm:
        npz_mat = sm["forecast_change_mV"]

    # Save audit sensitivity matrix
    pd.DataFrame(sens_mV, index=LEADS, columns=STARTS).to_csv(
        ROOT / f"audit/outputs/audit_{arch}_sensitivity_mV.csv"
    )

    max_idx = np.argwhere(sens_mV == sens_mV.max())
    assert len(max_idx) == 1
    pk_l, pk_t = int(max_idx[0][0]), int(max_idx[0][1])

    col_sums = sens_mV.sum(axis=0)
    total_sum = float(sens_mV.sum())

    res["occlusion"][arch] = {
        "best_pt_tensors_equal_best_through_60": best_tensors_equal_b60,
        "max_abs_diff_scratch_vs_norm_diff_mV": float(
            np.max(np.abs(sens_mV - sens_via_norm_diff_mV))
        ),
        "max_abs_diff_scratch_vs_report_csv_mV": float(np.max(np.abs(sens_mV - csv_mat))),
        "max_abs_diff_scratch_vs_saved_553_npz_mV": float(np.max(np.abs(sens_mV - npz_mat))),
        "strongest_lead": LEADS[pk_l],
        "strongest_interval_start_sample": int(STARTS[pk_t]),
        "strongest_interval_s": [STARTS[pk_t] / 100.0, (STARTS[pk_t] + 10) / 100.0],
        "max_sensitivity_mV": float(sens_mV.max()),
        "mean_sensitivity_mV": float(sens_mV.mean()),
        "final_interval_share_pct": float(100.0 * col_sums[-1] / total_sum),
        "final_1s_share_pct": float(100.0 * col_sums[-10:].sum() / total_sum),
        "limb_lead_consistency_max_violation_by_mask_mV": lead_violation_max_mV,
    }

    # Independently aggregate all 2,183 saved record_maps/*.npz by patient_id
    patient_peak_records = []
    ties_time = 0
    ties_lead = 0
    for pid, grp in meta_val.groupby("patient_id"):
        maps = []
        for eid in grp.ecg_id:
            with np.load(saved_map_dir / f"{int(eid)}.npz") as f:
                maps.append(f["forecast_change_mV"])
        avg_map = np.mean(maps, axis=0)
        ii, jj = np.where(avg_map == avg_map.max())
        if len(set(jj)) > 1:
            ties_time += 1
        if len(set(ii)) > 1:
            ties_lead += 1
        p_lead = LEADS[ii[0]] if len(set(ii)) == 1 else None
        p_start = int(STARTS[jj[0]]) if len(set(jj)) == 1 else None
        patient_peak_records.append((int(pid), len(grp), p_lead, p_start))

    other_patients = [r for r in patient_peak_records if r[0] != pid_553]
    assert len(patient_peak_records) == 1942
    assert len(other_patients) == 1941

    # Check both 60-epoch peak reference and 2-epoch pilot reference
    pilot_sub = (
        pilot_occ_csv.loc[pilot_occ_csv.model == label]
        .pivot(index="lead", columns="start_sample", values="forecast_change_mV")
        .loc[LEADS, STARTS]
        .to_numpy()
    )
    pii, pjj = np.where(pilot_sub == pilot_sub.max())
    pilot_lead, pilot_start = LEADS[pii[0]], int(STARTS[pjj[0]])

    final_time_matches = sum(1 for _, _, _, s in other_patients if s == 690)
    final_lead_time_matches = sum(
        1 for _, _, lead, s in other_patients if s == 690 and lead == LEADS[pk_l]
    )
    pilot_time_matches = sum(1 for _, _, _, s in other_patients if s == pilot_start)
    pilot_lead_time_matches = sum(
        1 for _, _, lead, s in other_patients if s == pilot_start and lead == pilot_lead
    )

    res["patient_recurrence"][arch] = {
        "total_fold9_patients": len(patient_peak_records),
        "excluded_patient_id": pid_553,
        "other_fold9_patients": len(other_patients),
        "time_ties": ties_time,
        "lead_ties": ties_lead,
        "final_interval_690_count": final_time_matches,
        "final_interval_690_pct": 100.0 * final_time_matches / len(other_patients),
        "final_interval_plus_60ep_lead_count": final_lead_time_matches,
        "final_interval_plus_60ep_lead_pct": 100.0 * final_lead_time_matches / len(other_patients),
        "pilot_2ep_ecg553_peak_lead": pilot_lead,
        "pilot_2ep_ecg553_peak_start_sample": pilot_start,
        "pilot_2ep_ecg553_max_mV": float(pilot_sub.max()),
        "pilot_ref_time_match_on_60ep_maps_count": pilot_time_matches,
        "pilot_ref_time_match_on_60ep_maps_pct": 100.0 * pilot_time_matches / len(other_patients),
        "pilot_ref_lead_time_match_on_60ep_maps_count": pilot_lead_time_matches,
    }

    # ECG 553 forecast stats
    fstats = waveform_stats(saved_pred_553, y_553_true, train_mean)
    fstats["sd_retention_pct"] = (
        100.0
        * fstats["lead_avg_sd_pop_mV"]
        / res["ecg_553_forecast_stats"]["Actual"]["lead_avg_sd_pop_mV"]
    )
    fstats["max_abs_diff_live_vs_saved_npz_mV"] = float(np.max(np.abs(base_mV - saved_pred_553)))
    res["ecg_553_forecast_stats"][label] = fstats

    # Damping mechanism diagnostics across all 2,183 fold-9 forecasts
    flat_preds = all_preds.reshape(len(all_preds), -1)  # (2183, 3600)
    flat_centered = flat_preds - flat_preds.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(flat_centered, full_matrices=False)
    var_explained = np.cumsum(svals**2) / np.sum(svals**2)
    diag = {
        "fold9_preds_top1_svd_var_pct": float(100.0 * var_explained[0]),
        "fold9_preds_top5_svd_var_pct": float(100.0 * var_explained[4]),
        "fold9_preds_top16_svd_var_pct": float(100.0 * var_explained[15]),
        "fold9_preds_effective_dim_99pct": int(np.searchsorted(var_explained, 0.99) + 1),
    }
    if arch == "cnn_lstm":
        w1 = model.head[0].weight.detach().numpy()
        w2 = model.head[3].weight.detach().numpy()
        sv_w2 = np.linalg.svd(w2, compute_uv=False)
        diag["head_linear1_shape"] = list(w1.shape)
        diag["head_linear2_shape"] = list(w2.shape)
        diag["head_input_rank_upper_bound"] = 16
        diag["head_w2_sv_top1_vs_top16_ratio"] = float(sv_w2[0] / sv_w2[15])
    res["damping_diagnostics"][label] = diag

res["stale_medium_recurrence_csv"] = med_rec_csv.to_dict(orient="records")
res["pilot_recurrence_csv"] = pilot_rec_csv.to_dict(orient="records")

OUT_JSON.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
