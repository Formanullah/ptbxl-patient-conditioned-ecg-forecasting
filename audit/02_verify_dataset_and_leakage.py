"""Audit Step 2: Independently verify PTB-XL dataset integrity, patient splits,
normalization statistics, missing demographics, prior_diagnoses leakage/likelihood,
study_v3 caches, ECG 553 raw WFDB signal, Phase-3 defect overlap, and end-of-record artifact.
"""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

ROOT = Path("/Users/omarfaruk/Project/ptbxl-patient-conditioned-ecg-forecasting")
OUT = ROOT / "audit/outputs/02_dataset_leakage.json"

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")

res = {}

# 1. Raw PTB-XL v1.0.3 verification
db = pd.read_csv(ROOT / "PTB-XL/ptbxl_database.csv")
scp = pd.read_csv(ROOT / "PTB-XL/scp_statements.csv", index_col=0)
diag_map = scp.loc[scp.diagnostic.eq(1), "diagnostic_class"].dropna().to_dict()

patient_fold_nunique = db.groupby("patient_id")["strat_fold"].nunique()
folds_train = db[db.strat_fold <= 8]
folds_val = db[db.strat_fold == 9]
folds_test = db[db.strat_fold == 10]

# Check age/sex/height/weight missingness & sentinel 300
age_num = pd.to_numeric(db.age, errors="coerce")
sex_num = pd.to_numeric(db.sex, errors="coerce")
height_num = pd.to_numeric(db.height, errors="coerce")
weight_num = pd.to_numeric(db.weight, errors="coerce")

# Check likelihood == 0.0 in scp_codes
total_diag_keys = 0
zero_likelihood_diag_keys = 0
records_with_zero_lik = 0
for codes_str in db.scp_codes:
    parsed = ast.literal_eval(codes_str)
    has_zero = False
    for k, v in parsed.items():
        if k in diag_map:
            total_diag_keys += 1
            if v == 0 or v == 0.0:
                zero_likelihood_diag_keys += 1
                has_zero = True
    if has_zero:
        records_with_zero_lik += 1

# Check prior_diagnoses logic independently
db_sorted = db.sort_values("ecg_id").reset_index(drop=True)
db_sorted["date"] = pd.to_datetime(db_sorted.recording_date, errors="coerce")
prior_count = 0
same_day_multi = 0
missing_date_count = int(db_sorted.date.isna().sum())
for _pid, grp in db_sorted.groupby("patient_id"):
    dates = grp.dropna(subset=["date"]).sort_values("date")
    unique_dates = dates.date.unique()
    if len(unique_dates) > 1:
        # Records on dates strictly after the patient's earliest date get prior history
        earliest = unique_dates.min()
        prior_count += int((dates.date > earliest).sum())
    if len(dates) > len(unique_dates):
        same_day_multi += int(len(dates) - len(unique_dates))

res["raw_ptbxl"] = {
    "total_records": int(len(db)),
    "unique_patients": int(db.patient_id.nunique()),
    "max_folds_per_patient": int(patient_fold_nunique.max()),
    "patient_overlap_across_official_splits": int(
        len(set(folds_train.patient_id) & set(folds_val.patient_id))
        + len(set(folds_train.patient_id) & set(folds_test.patient_id))
        + len(set(folds_val.patient_id) & set(folds_test.patient_id))
    ),
    "folds_1_8_records": int(len(folds_train)),
    "folds_1_8_patients": int(folds_train.patient_id.nunique()),
    "fold_9_records": int(len(folds_val)),
    "fold_9_patients": int(folds_val.patient_id.nunique()),
    "fold_10_records": int(len(folds_test)),
    "fold_10_patients": int(folds_test.patient_id.nunique()),
    "records500_dir_exists": (ROOT / "PTB-XL/records500").exists(),
    "records100_dir_exists": (ROOT / "PTB-XL/records100").exists(),
    "demographics": {
        "age_na": int(age_num.isna().sum()),
        "age_300_sentinel": int((age_num == 300).sum()),
        "age_gt_120": int((age_num > 120).sum()),
        "age_lt_0": int((age_num < 0).sum()),
        "sex_na_or_invalid": int((~sex_num.isin([0, 1])).sum()),
        "height_na": int(height_num.isna().sum()),
        "weight_na": int(weight_num.isna().sum()),
    },
    "scp_likelihood_zero": {
        "total_diagnostic_keys": total_diag_keys,
        "zero_likelihood_diagnostic_keys": zero_likelihood_diag_keys,
        "records_with_zero_likelihood_diag": records_with_zero_lik,
    },
    "prior_history_audit": {
        "records_with_strictly_prior_ecgs": prior_count,
        "same_timestamp_repeat_ecgs": same_day_multi,
        "missing_recording_dates": missing_date_count,
    },
}

# 2. Study v3 caches (medium & pilot)
for mode, cache_name in [("pilot", "854c862bdc7db347"), ("medium", "dd368375948bcb74")]:
    cdir = ROOT / "data/study_v3" / cache_name
    m_tr = pd.read_csv(cdir / "metadata_train.csv")
    m_va = pd.read_csv(cdir / "metadata_val.csv")
    w_tr = np.load(cdir / "waves_train.npy", mmap_mode="r")
    w_va = np.load(cdir / "waves_val.npy", mmap_mode="r")
    scaler_cache = json.loads((cdir / "scaler.json").read_text())

    # Independently compute train-history-only mean and population SD (ddof=0)
    mean_ind = np.zeros(12, dtype=np.float64)
    sq_ind = np.zeros(12, dtype=np.float64)
    n_samp = 0
    for i in range(0, len(w_tr), 128):
        chunk = np.asarray(w_tr[i : i + 128, :700, :], dtype=np.float64)
        mean_ind += chunk.sum(axis=(0, 1))
        sq_ind += np.square(chunk).sum(axis=(0, 1))
        n_samp += chunk.shape[0] * chunk.shape[1]
    mean_ind /= n_samp
    std_ind = np.sqrt(np.maximum(sq_ind / n_samp - mean_ind**2, 0.0))

    # Also compute mean/std if future were included or val were included (to confirm difference)
    full_tr_mean = np.asarray(w_tr[:, :, :], dtype=np.float64).mean(axis=(0, 1))
    val_mean = np.asarray(w_va[:, :700, :], dtype=np.float64).mean(axis=(0, 1))

    res[f"study_v3_{mode}"] = {
        "cache_dir": str(cdir),
        "train_records": int(len(m_tr)),
        "train_patients": int(m_tr.patient_id.nunique()),
        "train_pct_of_full_folds_1_8_patients": round(
            100 * m_tr.patient_id.nunique() / folds_train.patient_id.nunique(), 2
        ),
        "train_folds_present": sorted(m_tr.strat_fold.unique().tolist()),
        "val_records": int(len(m_va)),
        "val_patients": int(m_va.patient_id.nunique()),
        "val_folds_present": sorted(m_va.strat_fold.unique().tolist()),
        "val_min_ecg_id": int(m_va.ecg_id.min()),
        "val_contains_ecg_553": bool((m_va.ecg_id == 553).any()),
        "patient_overlap_train_val": int(len(set(m_tr.patient_id) & set(m_va.patient_id))),
        "waves_train_shape": list(w_tr.shape),
        "waves_val_shape": list(w_va.shape),
        "scaler_max_abs_mean_diff": float(
            np.max(np.abs(mean_ind - np.asarray(scaler_cache["mean"])))
        ),
        "scaler_max_abs_std_diff": float(np.max(np.abs(std_ind - np.asarray(scaler_cache["std"])))),
        "scaler_fitted_samples_expected": int(n_samp),
        "scaler_fitted_samples_recorded": int(scaler_cache["fitted_samples_per_lead"]),
        "diff_from_train_1000samp_mean_mV": float(np.max(np.abs(mean_ind - full_tr_mean))),
        "diff_from_val_700samp_mean_mV": float(np.max(np.abs(mean_ind - val_mean))),
    }

# 3. Verify raw WFDB files vs waves_val.npy for ECG 553 + 20 sampled records, plus Phase-3 defects
sys.path.insert(0, str(ROOT / "src"))
from ptbxl_forecast.quality import defect_table  # noqa: E402

med_dir = ROOT / "data/study_v3/dd368375948bcb74"
m_va = pd.read_csv(med_dir / "metadata_val.csv")
w_va = np.load(med_dir / "waves_val.npy", mmap_mode="r")

row_553 = int(np.flatnonzero(m_va.ecg_id == 553)[0])
meta_553 = m_va.iloc[row_553]
wfdb_553, fields_553 = wfdb.rdsamp(str(ROOT / "PTB-XL" / meta_553.filename_lr))
wfdb_match_553 = bool(np.array_equal(wfdb_553.astype(np.float32), w_va[row_553]))

sample_indices = np.linspace(0, len(m_va) - 1, 20, dtype=int).tolist()
sample_max_diff = 0.0
observed_sig_names = set()
for idx in sample_indices:
    sig, info = wfdb.rdsamp(str(ROOT / "PTB-XL" / m_va.iloc[idx].filename_lr))
    observed_sig_names.add(tuple(info["sig_name"]))
    assert info["fs"] == 100 and info["units"] == ["mV"] * 12
    assert [signal.upper() for signal in info["sig_name"]] == [lead.upper() for lead in LEADS]
    sample_max_diff = max(
        sample_max_diff, float(np.max(np.abs(sig.astype(np.float32) - w_va[idx])))
    )

defects_val = defect_table(np.asarray(w_va), pd.Index(m_va.ecg_id))
ecg_553_defects = defects_val.loc[553].to_dict()
ecg_553_defects = {k: bool(v) for k, v in ecg_553_defects.items()}

# Check last 10 samples (990:1000) vs preceding 10 samples (980:990) in fold 9
last10_abs_diff = np.abs(
    np.asarray(w_va[:, 990:1000, :], dtype=np.float64)
    - np.asarray(w_va[:, 980:990, :], dtype=np.float64)
)
last10_max_abs_jump_553 = float(
    np.max(np.abs(w_va[row_553, 990:1000, :] - w_va[row_553, 989:990, :]))
)

pid_553 = int(meta_553.patient_id)
pid_553_ecgs = m_va.loc[m_va.patient_id == pid_553, "ecg_id"].tolist()

res["ecg_553_and_fold9_quality"] = {
    "ecg_553_row_in_val": row_553,
    "ecg_553_patient_id": pid_553,
    "ecg_553_patient_ecgs_in_fold9": [int(x) for x in pid_553_ecgs],
    "ecg_553_age": float(meta_553.age) if pd.notna(meta_553.age) else None,
    "ecg_553_sex": int(meta_553.sex) if pd.notna(meta_553.sex) else None,
    "ecg_553_device": str(meta_553.device),
    "ecg_553_scp_codes": str(meta_553.scp_codes),
    "ecg_553_filename_lr": str(meta_553.filename_lr),
    "ecg_553_wfdb_leads": fields_553["sig_name"],
    "ecg_553_wfdb_units": fields_553["units"],
    "ecg_553_wfdb_fs": fields_553["fs"],
    "ecg_553_wfdb_exact_match": wfdb_match_553,
    "sampled_20_records_sig_names": [list(t) for t in sorted(observed_sig_names)],
    "sampled_20_records_max_abs_diff_vs_wfdb": sample_max_diff,
    "fold9_phase3_defect_counts": {col: int(defects_val[col].sum()) for col in defects_val.columns},
    "fold9_clean_records_expected": int((~defects_val["any"]).sum()),
    "ecg_553_defects": ecg_553_defects,
    "ecg_553_last10_max_abs_jump_from_s989_mV": last10_max_abs_jump_553,
}

# Check medium checkpoint scaler.json matches cache scaler.json
for arch in ("cnn_lstm", "fusion_tft"):
    ckpt_scaler = json.loads(
        (
            ROOT
            / "results/cnn_lstm_fusion_tft_7s3s"
            / "medium"
            / "checkpoints"
            / f"{arch}_P0_F0_lr0.0005_h16_e60"
            / "scaler.json"
        ).read_text()
    )
    cache_scaler = json.loads((med_dir / "scaler.json").read_text())
    res[f"checkpoint_scaler_matches_cache_{arch}"] = ckpt_scaler == cache_scaler

OUT.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
