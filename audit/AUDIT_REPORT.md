# Independent Scientific and Code Audit — PTB-XL ECG Forecasting Project

**Audit Date:** 2026-12-09  
**Audited Repository:** `/Users/omarfaruk/Project/ptbxl-patient-conditioned-ecg-forecasting`  
**Audit Scope:** Full repository structure, source code (three experimental generations), PTB-XL v1.0.3 dataset integrity & leakage controls, 60-epoch training histories & checkpoints, scratch-reproduced temporal occlusion on ECG 553, patient-level peak recurrence, waveform damping & baseline comparisons across fold 9, explainability report (`explainability.tex`/`.pdf`), and presentation deck (`PTBXL_ECG_forecasting.pptx`, with emphasis on Slides 24, 33, and 34).  
**Audit Independence:** All numerical calculations, model inferences, temporal occlusion perturbations, and dataset-wide aggregations were independently re-implemented from raw WFDB records, `.npy` caches, `.pt` checkpoints, and `.npz` prediction/map artifacts inside `audit/` without modifying any original repository files or retraining any models.

---

## A. Executive Summary

**Are the project results scientifically reliable and presentation-ready?**

1. **Numerical Integrity of the 7s-to-3s Explainability Artifacts — VERIFIED:** Every numerical claim reported in `reports/explainability/explainability.tex` (`.pdf`), `reports/explainability/ecg_553_60epoch/`, `reports/explainability/validation_damping/`, and Slides 33–34 of `PTBXL_ECG_forecasting.pptx` is **mathematically accurate and independently reproducible** to machine precision (`≤ 2.03 × 10⁻⁹ mV` on occlusion sensitivity; `≤ 1.68 × 10⁻⁷ mV` on live `.eval()` model forecasts vs `val_predictions.npz`). No fabricated numbers or arithmetic errors were found in those tables.
2. **Presentation & Scientific Readiness — REQUIRES CORRECTIONS BEFORE PRESENTATION:** Despite clean arithmetic, the project exhibits **critical methodological disconnects and presentation disclosures gaps** that a senior ML reviewer or university professor will immediately challenge:
   - **Incompatible "CNN-LSTM" models across the same slide deck:** Slides 11–32 evaluate the Phase 9–17 `CNN-LSTM` (`700 → 290` trimmed horizon, causal `0.67 Hz` decomposition `24`-channel input, `L1` loss, `hidden=128`, `2` layers, `15,023` training patients, `2,179` cleaned fold-9 records), whereas Slides 33–34 evaluate a completely different, under-resourced `medium` `7s → 3s` `CNN-LSTM` (`700 → 300` untrimmed horizon including the `100 ms` conversion artifact, raw `12`-channel `P0/F0` input, `MSE` loss, `hidden=16`, `1` layer, only **`1,500` training patients (9.98% of folds 1–8)**, `2,183` uncleaned fold-9 records). Neither Slides 33–34 nor `explainability.tex` disclose the `1,500`-patient training subset, `hidden=16`, `MSE` loss, or untrimmed `300`-sample target.
   - **Misleading "60-epoch" figure/slide labeling:** `ecg_553_occlusion_60epoch.png` titles both panels `"CNN-LSTM (60 epochs)"` and `"TFT (60 epochs)"` with suptitle `"60-epoch checkpoints"`, and Slide 33 visible text says `"Both 60-epoch runs"`, while omitting on the visible slide that the evaluated checkpoints are **epoch 5** (CNN-LSTM, which severely overfits after epoch 13) and **epoch 38** (TFT). That essential detail appears only in Slide 33 speaker notes and `explainability.tex` text.
   - **Contradicted disclaimer on Slide 34 and `explainability.tex`:** Both explicitly state *"One record cannot establish ... collapse across patients"*, even though `reports/explainability/validation_damping/summary.csv` (already present in the repo!) proves severe **dataset-wide damping across all 2,183 fold-9 ECGs / 1,942 patients**: 100% of records have predicted-to-actual temporal SD ratio `< 1.0`, with median retention **10.5%** (CNN-LSTM) and **5.0%** (TFT).
   - **Severe architectural bottleneck & near-trivial accuracy in the 7s-to-3s models:** CNN-LSTM compresses a 700-sample 12-lead ECG through a **16-dimensional** LSTM hidden state into a single `Linear(128, 3600)` layer (`464,400` of `484,848` parameters = **95.78%**), yielding `val_mse_normalized = 1.0655` vs `1.0744` for a constant training-mean baseline (only **0.8%** MSE reduction, beating constant-mean MAE on only **57.1%** of records). TFT's forecasts across all 2,183 fold-9 records lie in a **7-dimensional** linear subspace (99% SVD variance), retaining `< 4%` temporal SD on all precordial leads `V1–V6`.
   - **Silent static-feature bug in `models/tft.py`:** `TFTForecaster` accepts `static_dim` and `static` arguments and **silently discards them** (`max_abs_diff == 0.0`).
   - **Broken working-tree reproducibility:** `tools/` is empty in the working tree; `regenerate.py` only runs because it extracts `tools/explain_forecast_pair.py` from git commit `864a17e9844cb1fd4882ffa29d6019c053c076a3`, while `medium/comparison/.../recurrence.csv` still retains the stale **0.6%** TFT pilot-reference number instead of **46.6%**.

---

## B. Verified Results

> **Provenance legend:**  
> - **Live-reproduced:** Independently re-executed by running `.eval()` inference on the `.pt` checkpoints against raw WFDB / `.npy` inputs (`audit/03_verify_training_and_checkpoints.py`, `audit/04_verify_temporal_occlusion_and_ecg553.py`).  
> - **Artifact-verified:** Independently recalculated from saved `val_predictions.npz`, `record_maps/*.npz`, `history.csv`, `waves_train.npy`, and `waves_val.npy` (`audit/02`, `03`, `04`, `05`).

### B.1 Temporal Occlusion & Patient-Level Recurrence (Section 6)

| Reported result | Independently calculated result | Status | Evidence |
|---|---:|---|---|
| CNN-LSTM training budget / selected epoch: `60` / `5` | `60` epochs completed; argmin `(val_patient_macro_mae_mV, val_rmse_mV)` = epoch `5` (`0.113136 mV`); `best.pt["epoch"] == 5` | **Verified** (artifact & live) | `history.csv`, `best.pt`, `audit/outputs/03_checkpoints.json` |
| TFT training budget / selected epoch: `60` / `38` | `60` epochs completed; argmin `(val_patient_macro_mae_mV, val_rmse_mV)` = epoch `38` (`0.108669 mV`); `best.pt["epoch"] == 38` | **Verified** (artifact & live) | `history.csv`, `best.pt`, `audit/outputs/03_checkpoints.json` |
| CNN-LSTM strongest lead & interval: `aVR`, `6.90–7.00 s` | `aVR`, `start_sample = 690` (`6.90–7.00 s`) | **Verified** (live scratch occlusion) | `audit/outputs/04_ecg553_occlusion.json` |
| TFT strongest lead & interval: `I`, `6.90–7.00 s` | `I`, `start_sample = 690` (`6.90–7.00 s`) | **Verified** (live scratch occlusion) | `audit/outputs/04_ecg553_occlusion.json` |
| CNN-LSTM max sensitivity: `0.014504 mV` | `0.014504365 mV` (`max diff vs CSV = 2.03e-9 mV`) | **Verified** (live scratch occlusion) | `audit/outputs/04_ecg553_occlusion.json` |
| TFT max sensitivity: `0.002579 mV` | `0.002579096 mV` (`max diff vs CSV = 1.03e-9 mV`) | **Verified** (live scratch occlusion) | `audit/outputs/04_ecg553_occlusion.json` |
| CNN-LSTM mean sensitivity: `0.00007755 mV` | `0.00007755044 mV` | **Verified** (live scratch occlusion) | `audit/outputs/04_ecg553_occlusion.json` |
| TFT mean sensitivity: `0.00011264 mV` | `0.00011264167 mV` | **Verified** (live scratch occlusion) | `audit/outputs/04_ecg553_occlusion.json` |
| CNN-LSTM final-interval sensitivity share: `86.8%` | `86.7896%` (`sum(col 69) / sum(all 840 cells)`) | **Verified** (live scratch occlusion) | `audit/outputs/04_ecg553_occlusion.json` |
| TFT final-interval sensitivity share: `10.4%` | `10.4056%` (`sum(col 69) / sum(all 840 cells)`) | **Verified** (live scratch occlusion) | `audit/outputs/04_ecg553_occlusion.json` |
| Total other validation patients: `1,941` | `1,942` unique fold-9 patients minus patient `10977` (ECG `553`) = `1,941` unique patients | **Verified** (artifact, 2,183 `.npz` maps) | `audit/outputs/04_ecg553_occlusion.json` |
| CNN-LSTM final-interval recurrence: `1,795 / 1,941 (92.5%)` | `1,795 / 1,941 = 92.4781%` (`195 / 1,941 = 10.046%` also matching `aVR`) | **Verified** (artifact, 2,183 `.npz` maps) | `audit/outputs/04_ecg553_occlusion.json` |
| TFT final-interval recurrence: `905 / 1,941 (46.6%)` | `905 / 1,941 = 46.6255%` (`41 / 1,941 = 2.112%` also matching lead `I`) | **Verified** (artifact, 2,183 `.npz` maps) | `audit/outputs/04_ecg553_occlusion.json` |
| Earlier TFT `0.6%` (`12 / 1,941`) explained by 2-epoch reference | `12 / 1,941 = 0.6182%` matches `start_sample == 20` (`0.20–0.30 s`), which was the 2-epoch pilot ECG 553 TFT peak (`aVR`, `0.000334 mV`) | **Verified** (artifact; stale `recurrence.csv` used hardcoded `REFERENCE_START["fusion_tft"]=20`) | `audit/outputs/04_ecg553_occlusion.json`, `validation_pair.py:18` |

### B.2 ECG 553 Forecast Variation, Accuracy & Baselines (Section 7)

| Reported result | Independently calculated result | Status | Evidence |
|---|---:|---|---|
| Actual ECG temporal variance / SD / ptp | `0.0261665 mV²` / `0.148513 mV` / `1.270333 mV` | **Verified** (raw WFDB & `.npz` match) | `audit/outputs/04_ecg553_occlusion.json` |
| CNN-LSTM temporal variance / SD / ptp | `0.0002271 mV²` / `0.014077 mV` / `0.093281 mV` | **Verified** (live `.eval()` & `.npz` match `2.11e-8`) | `audit/outputs/04_ecg553_occlusion.json` |
| TFT temporal variance / SD / ptp | `0.0000351 mV²` / `0.005097 mV` / `0.025383 mV` | **Verified** (live `.eval()` & `.npz` match `6.97e-8`) | `audit/outputs/04_ecg553_occlusion.json` |
| CNN-LSTM temporal SD retention: `9.5%` | `0.0140771 / 0.1485128 = 9.4787%` | **Verified** | `audit/outputs/04_ecg553_occlusion.json` |
| TFT temporal SD retention: `3.4%` | `0.0050972 / 0.1485128 = 3.4322%` | **Verified** | `audit/outputs/04_ecg553_occlusion.json` |
| CNN-LSTM MAE / RMSE on ECG 553 | `0.086738 mV` / `0.163301 mV` | **Verified** | `audit/outputs/04_ecg553_occlusion.json` |
| TFT MAE / RMSE on ECG 553 | `0.087485 mV` / `0.162535 mV` | **Verified** | `audit/outputs/04_ecg553_occlusion.json` |
| Constant per-lead training-mean MAE on ECG 553: `0.086033 mV` | `0.08603304 mV` (RMSE `0.162816 mV`) | **Verified** (from `waves_train[:,:700]`) | `audit/outputs/04_ecg553_occlusion.json` |
| Mean abs departure from training mean (`0.01046` / `0.01074 mV`) | `0.010457 mV` (CNN-LSTM) / `0.010737 mV` (TFT) | **Verified** | `audit/outputs/04_ecg553_occlusion.json` |

### B.3 Dataset-Wide Fold-9 Damping & Baseline Evaluation (Section 8)

| Measurement (Fold 9: 2,183 ECGs, 1,942 patients) | Independently calculated result | Status | Evidence |
|---|---:|---|---|
| Record SD ratio: Mean / Median / IQR (CNN-LSTM) | `0.1161` / `0.1047` / `0.0643` (`Q1=0.0779`, `Q3=0.1422`, `100% < 1.0`) | **Verified** (matches `validation_damping/summary.csv` to `8e-17`) | `audit/outputs/05_dataset_wide.json` |
| Record SD ratio: Mean / Median / IQR (TFT) | `0.0653` / `0.0498` / `0.0431` (`Q1=0.0339`, `Q3=0.0770`, `100% < 0.5`) | **Verified** (matches `summary.csv` to `5e-17`) | `audit/outputs/05_dataset_wide.json` |
| Patient SD ratio: Median (CNN-LSTM / TFT) | `0.1053` / `0.0503` (`1,942` patients) | **Verified** | `audit/outputs/05_dataset_wide.json` |
| Constant training-mean baseline (Fold 9) | Record MAE `0.114353 mV`, RMSE `0.236508 mV`; Patient MAE `0.113842 mV` | **Verified** | `audit/outputs/05_dataset_wide.json` |
| CNN-LSTM vs constant training mean | Record MAE `0.113724 mV` (wins `1,247/2,183 = 57.1%`), RMSE `0.235647 mV` (wins `63.7%`); Patient MAE wins `1,135/1,942 = 58.4%` | **Verified** | `audit/outputs/05_dataset_wide.json` |
| TFT vs constant training mean | Record MAE `0.109195 mV` (wins `1,841/2,183 = 84.3%`), RMSE `0.233554 mV` (wins `71.8%`); Patient MAE wins `1,655/1,942 = 85.2%` | **Verified** | `audit/outputs/05_dataset_wide.json` |
| CNN-LSTM & TFT vs persistence (`0.1604 mV` MAE) & repeat-3s (`0.1709 mV` MAE) | CNN-LSTM beats persistence on `75.5%` records (`94.0%` RMSE); TFT beats persistence on `82.3%` records (`96.6%` RMSE) | **Verified** | `audit/outputs/05_dataset_wide.json` |
| Fold-10 test predictions in `7s3s` study | None exist (`0` test `.npz`/`.json` files) | **Verified** (absence confirmed) | `audit/outputs/05_dataset_wide.json` |

---

## C. Critical Issues (Could Invalidate Interpretations or Mislead Reviewers)

1. **Unannounced Cohort, Architecture, Loss, and Horizon Mismatch Between Slides 11–32 and Slides 33–34 (`PTBXL_ECG_forecasting.pptx` & `explainability.tex`):**
   - Slides 11–32 evaluate the Phase 9–17 `CNN-LSTM` (`hidden=128`, `depth=2`, strided Conv1d stem `700 → 175`, `24`-channel causal `0.67 Hz` decomposition, `L1` loss, `15,023` training patients, `290`-sample trimmed horizon excluding the `100 ms` `500 → 100 Hz` edge artifact, `2,179` cleaned fold-9 records).
   - Slides 33–34 and `reports/explainability/explainability.tex` evaluate the `study_v3` `medium` `CNN-LSTM` (`hidden=16`, `depth=1`, `AvgPool1d(2)` `700 → 350`, `12`-channel raw `P0/F0` input, `MSE` loss, only **`1,500` training patients (9.98% of folds 1–8)**, untrimmed `300`-sample horizon including the `100 ms` artifact—which reaches `1.455 mV` stride-5 difference vs 500 Hz on ECG 553's last 100 ms—and `2,183` uncleaned fold-9 records).
   - **Impact:** Calling both `"CNN-LSTM"` without disclosing these differences on Slides 33–34 invalidates any direct comparison between Slide 24/28's CNN-LSTM (`MAE 0.0911 mV` fold-9 single / `0.0866` CV) and Slide 33–34's CNN-LSTM (`MAE 0.1137 mV` fold-9).

2. **Contradiction Between Reported Disclaimer and Existing Evidence on Mean Collapse:**
   - Slide 34 speaker notes and `explainability.tex` line 29 assert: *"One record cannot establish that damping causes low sensitivity or that either model collapsed across patients."*
   - Yet `reports/explainability/validation_damping/summary.csv` (computed earlier in the repo and independently verified in `audit/outputs/05_dataset_wide.json`) demonstrates **universal dataset-wide damping** across all `2,183` fold-9 records (`1,942` patients): `100%` of CNN-LSTM predictions retain `< 56%` of actual temporal SD (median `10.47%`), and `100%` of TFT predictions retain `< 48%` of actual temporal SD (median `4.98%`; `84.4%` retain `< 10%`). On precordial leads `V2–V5`, TFT's median SD retention is **0.93%–2.65%**.
   - Presenting ECG 553 as if dataset-wide damping were unknown when the project's own directory already proves it is a critical reporting inconsistency.

3. **Severe Capacity & Rank Bottleneck in `7s3s` `CNN-LSTM` (`hidden=16`) + Overfitting Collapse:**
   - `CNNLSTMForecaster` maps a `16`-dimensional final LSTM hidden state through `Linear(16, 128) → ReLU → Dropout(0.2) → Linear(128, 3600)` (`464,400` parameters = **95.78%** of the model in the last layer). Every forecast is constrained to a nonlinear manifold parameterized by at most `16` scalars.
   - Across `60` epochs on `1,500` training patients, CNN-LSTM overfits immediately: `val_mse_normalized` reaches `1.0655` at epoch 5 (vs `1.0744` constant training-mean baseline—only **0.8%** below the trivial mean!), hits `1.0632` at epoch 13, and then degrades monotonically to `1.0931` at epoch 60 while training MSE drops to `0.8494`.

---

## D. Major Issues (Methodological or Implementation Weaknesses)

1. **Silent Static-Feature Bug in `TFTForecaster` (`results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/models/tft.py:31-84`):**
   - `TFTForecaster.__init__` accepts `static_dim=0`, and `forward(self, history, static=None)` accepts `static`, yet neither parameter is referenced anywhere (`static_max_abs_diff == 0.0`). Any future conditioned TFT experiment built on this class would silently behave as ECG-only `F0`.
2. **Loss / Selection Metric Mismatch (`train.py:96, 293` and `models/fusion_tft.py:28`):**
   - `FusionTFTForecaster` instantiates `TemporalFusionTransformer(..., loss=MultiLoss([MAE() for _ in LEADS]))`, giving the false appearance of L1/MAE training, whereas `train.py:96` trains with `F.mse_loss(prediction, y)` (directly explaining MSE-driven regression-to-the-mean damping). Meanwhile, checkpoint selection (`train.py:293`) uses `(val_patient_macro_mae_mV, val_rmse_mV)`, selecting epoch 5 (CNN-LSTM) and epoch 38 (TFT) instead of the `val_mse_normalized` minima (epoch 13 and epoch 55).
3. **Single-Lead Occlusion Violates Physical Einthoven/Goldberger Relations (`max violation = 0.9187 mV`):**
   - Masking one limb lead (e.g., `aVR`) while leaving `I`, `II`, `III`, `aVL`, `aVF` unmasked creates algebraically impossible 12-lead inputs (`aVR ≠ -(I+II)/2` by up to `0.919 mV` on ECG 553). For CNN-LSTM, its peak sensitivity (`0.014504 mV`) occurs when masking `aVR`—a completely derived lead!
4. **Visible Slide / Figure Title Misattribution (`epoch 5` & `epoch 38` vs `"60 epochs"`):**
   - `ecg_553_occlusion_60epoch.png` titles read `"CNN-LSTM (60 epochs)"` and `"TFT (60 epochs)"` and Slide 33 reads `"Both 60-epoch runs"`, without visibly disclosing on Slide 33 that the evaluated checkpoints are **epoch 5** and **epoch 38** (this is hidden in speaker notes).
5. **Stale `recurrence.csv` and Missing Working-Tree Scripts (`tools/`):**
   - `results/cnn_lstm_fusion_tft_7s3s/medium/comparison/.../recurrence.csv` still reports `12 / 1,941 (0.618%)` for `fusion_tft` because `validation_pair.py:18` hardcoded the 2-epoch pilot `REFERENCE_START["fusion_tft"] = 20` and `lead == "aVR"`. Moreover, `tools/explain_forecast_pair.py` and `tools/validation_pair.py` were deleted from `tools/`, forcing `regenerate.py` to shell out to `git show 864a17e9844cb1fd4882ffa29d6019c053c076a3:...`.
6. **Zero-Likelihood SCP Codes Treated as Present (`preprocessing.py:118`, `src/ptbxl_forecast/data.py:73`):**
   - In `ptbxl_database.csv`, `213` records contain diagnostic SCP codes with `likelihood = 0.0` (e.g., `'SR': 0.0` on ECG 553; diagnostic keys with `0.0` in `213` records). Both `prior_diagnoses()` and `load_metadata()` check dictionary key membership only, treating `0.0` identically to `100.0`.
7. **Legacy 300-to-150 Pipeline Underperforms Persistence & Contrastive Learning Degraded Accuracy:**
   - Verified in `PTB-XL/output/pdf/ecg_forecasting_report/evidence/model_comparison.csv`: on the 500 Hz pilot (`450/100/100` patients, `5` epochs), all 8 neural runs (`MAE 0.1501–0.1557 mV`) are worse than `persistence` (`0.1415 mV`). Adding `nt_xent` contrastive loss **was genuinely active** (not zero—`aux` is zero only in non-contrastive runs where `contrastive=False`), tripled training time (`8.8 s → 28.1 s`, `15.7 s → 47.4 s`), and **worsened** test MAE (`+1.56 µV` CNN-LSTM, `+1.75 µV` LSTM).
8. **Shared Linear Color Scale Legibility on `ecg_553_occlusion_60epoch.png`:**
   - Using `vmin=0, vmax=0.014504 mV` for both panels is mathematically fair (`regenerate.py:148`), but because TFT's peak (`0.002579 mV`) is `5.6×` smaller than CNN-LSTM's, TFT's heatmap appears nearly uniformly black except for a faint purple strip along `III`/`aVR`/`I`, visually understating TFT's distributed sensitivity (`mean 0.00011264 mV` > CNN-LSTM's `0.00007755 mV`!).

---

## E. Minor Issues

1. **Origin of ECG 553 Not Explained:** ECG `553` is a clean record (`AT-6 C`, age 78, female, `NORM`, patient `10977`), which became the reference example solely because `553` was `min(ecg_id)` in the 12-patient pilot cache (`854c862bdc7db347`), whereas `min(ecg_id)` in full fold 9 is `8` (`pre_specified_ecg_id: 8` in `val.json`).
2. **Unweighted Batch Loss Mean in Main Trainer (`src/ptbxl_forecast/training.py:80, 87-88`):** `losses.append(batch_loss.item())` averages unweighted batch means even when the final mini-batch is smaller than `batch_size=64` (and `512` in holdout).
3. **Checkpoint Selection Tolerance Edge Case (`src/ptbxl_forecast/training.py:92, 99`):** Weights are saved when `val < best - 1e-6`, whereas `best_epoch` is reported via `np.argmin(holdout_loss) + 1`, which could diverge if an improvement is `< 1e-6`.
4. **Hardcoded Absolute Paths in `run.json:139` & `provenance.json:8`:** `"cache": "/Users/omarfaruk/Project/..."` breaks portability across machines.
5. **Context Manager Leak in `regenerate.py:47`:** `torch.inference_mode().__enter__()` is called at module scope without `__exit__()`.
6. **Dead / Shadowed File (`results/.../source/467dae752d5b534e/models.py`):** Shadowed by the `models/` package directory; also left over from an earlier schema.
7. **Unused `projector` Parameters in Non-Contrastive Legacy Models (`archive/legacy_2ad3e68/src/models.py:68`):** Adds `24,768` untrained parameters to non-contrastive parameter counts (disclosed via `parameters_used_by_loss`, but still inflates `parameters`).
8. **Patient Privacy Check:** Passed. Only de-identified PTB-XL `patient_id` and `ecg_id` are used; ages `> 89` are masked to `300` (293 records) and treated as missing; no PII/PHI exists in code, logs, or outputs.

---

## F. Code Review Findings

| File | Function / Symbol | Lines | Issue & Explanation | Proposed Fix |
|---|---|---:|---|---|
| `results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/models/tft.py` | `TFTForecaster.__init__`, `forward` | 31–84 | Accepts `static_dim` and `static`, never uses them (`max_abs_diff = 0.0`). | Embed `static` via `nn.Linear(static_dim, hidden)` and concatenate/add to `x` or head, or raise `ValueError` if `static_dim > 0`. |
| `results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/models/fusion_tft.py` | `FusionTFTForecaster.__init__` | 28 | Passes `loss=MultiLoss([MAE() ...])` to `TemporalFusionTransformer`, which is ignored because `train.py:96` computes `F.mse_loss`. | Remove misleading `MAE()` loss or make `train.py` respect a configurable L1/MSE loss. |
| `results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/models/cnn_lstm.py` | `CNNLSTMForecaster.__init__` | 14, 35–43 | `hidden=16` bottleneck feeds `Linear(16,128) → Linear(128,3600)` (95.78% of params in final linear layer), severely restricting forecast rank (`dim ≤ 16`). | Increase `hidden` (≥128), use sequence/query decoding or factorized temporal-lead head, and use `L1` + structural/skip terms. |
| `results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/models.py` | `Forecaster` | 1–130 | Entire file is shadowed by `models/__init__.py` package and never imported. | Delete dead `models.py` in active source trees (do not alter frozen snapshots). |
| `results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/train.py` | `epoch`, `train_run` | 96, 293 | Trains with `F.mse_loss` (encouraging mean collapse) but selects checkpoints by `(patient_macro_mae_mV, rmse_mV)`. | Align training loss and validation selection metric (e.g., L1 + timing/morphology gatekeepers). |
| `results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/preprocessing.py` & `src/ptbxl_forecast/data.py` | `prior_diagnoses`, `load_metadata` | 118 / 73 | Ignores SCP likelihood values (`0.0` treated identically to `100.0`; affects `213` records). | Filter `k for k, v in parsed.items() if v > 0` or explicitly separate unknown-likelihood (`0.0`) codes. |
| `git:864a17e:tools/validation_pair.py` | `REFERENCE_START`, `patient_peaks` | 18, 125 | Hardcoded pilot reference `fusion_tft: 20` and `lead == "aVR"`, producing stale `0.6%` in `medium/.../recurrence.csv`. | Pass reference `(lead, start_sample)` dynamically from the evaluated run's ECG 553 peak. |
| `reports/explainability/ecg_553_60epoch/regenerate.py` | module body | 27–36, 47 | Calls `git show <hash>:tools/...` because `tools/` was deleted from working tree; leaves `torch.inference_mode().__enter__()` unclosed. | Restore `tools/` or vendor `occlude()` cleanly; use `with torch.inference_mode():`. |
| `src/ptbxl_forecast/training.py` | `train_forecaster` | 80–99 | Unweighted mean of batch losses biases final partial batch; `best_epoch = argmin(...)` can mismatch `val < best - 1e-6` checkpointing. | Weight batch losses by `len(inp)` and record `best_epoch` inside the `if val < best - 1e-6:` branch. |
| `reports/presentation/build_presentation.py` | Slide 33–34 | 1595–1640 | Omits `medium` cohort size (`1,500` pts), `hidden=16`, `MSE` loss, untrimmed `300`-sample target, and `epoch 5/38` checkpoint selection from visible slides. | Add explicit model/protocol subtitle and disclose fold-9 damping distribution from `validation_damping`. |

---

## G. Scientific Conclusion Review

1. **"CNN-LSTM shows concentrated recent-history sensitivity."** — **Verified (for ECG 553 & 92.5% of fold-9 patients under single-lead 100 ms occlusion, 7s-3s F0 `hidden=16` model).**  
   *Evidence:* `86.79%` of summed sensitivity on ECG 553 falls in `6.90–7.00 s` (`99.99993%` in the final `1.0 s`), and `1,795/1,941` (`92.48%`) other fold-9 patients peak in `6.90–7.00 s`. Caveat: single-lead masking breaks limb-lead algebraic consistency (up to `0.919 mV`), and this applies to the `hidden=16` MSE model (not directly tested on the Phase 17 `sn4`-gated model, though Slide 24 gradient saliency on the Phase 12 model independently showed `70%` residual saliency in the final `1 s`).
2. **"TFT shows more distributed temporal sensitivity."** — **Verified (on ECG 553 and relative to CNN-LSTM).**  
   *Evidence:* On ECG 553, TFT's final `100 ms` accounts for only `10.41%` of summed sensitivity (`22.19%` in the final `1 s`), with higher average cell sensitivity (`0.00011264 mV` vs `0.00007755 mV`) despite a `5.6×` lower peak (`0.002579 mV` vs `0.014504 mV`). Across fold-9 patients, only `46.63%` (`905/1,941`) peak in the final `100 ms` (vs `92.48%` for CNN-LSTM).
3. **"CNN-LSTM's final-interval peak timing is more consistent across validation patients."** — **Verified (within the `1,941` other fold-9 patients).**  
   *Evidence:* `92.48%` (`1,795/1,941`) vs `46.63%` (`905/1,941`), with zero time ties in patient-averaged maps. Peak lead+time consistency is low for both (`10.05%` aVR for CNN-LSTM, `2.11%` lead I for TFT).
4. **"Both models produce strongly damped forecasts for ECG 553."** — **Verified (and extends across all 2,183 fold-9 records).**  
   *Evidence:* On ECG 553, CNN-LSTM retains `9.48%` of actual temporal SD (`0.014077` vs `0.148513 mV`; peak-to-peak `0.0933` vs `1.2703 mV`) and TFT retains `3.43%` (`0.005097 mV`; peak-to-peak `0.0254 mV`). Dataset-wide across fold 9, median SD retention is `10.47%` (CNN-LSTM) and `4.98%` (TFT).
5. **"The constant-mean baseline achieves slightly lower MAE for ECG 553."** — **Verified (specific to ECG 553; reversed dataset-wide).**  
   *Evidence:* On ECG 553, constant per-lead training-mean MAE is `0.086033 mV` vs `0.086738 mV` (CNN-LSTM) and `0.087485 mV` (TFT). Across all `2,183` fold-9 records, both models beat the constant-mean baseline on average (`0.113724` and `0.109195` vs `0.114353 mV`, winning on `57.1%` and `84.3%` of records).
6. **"Temporal occlusion measures forecast sensitivity rather than forecasting accuracy."** — **Verified.**  
   *Evidence:* Occlusion computes `|f(x_masked) - f(x)|` without referencing ground-truth `y`. On ECG 553, CNN-LSTM has higher peak sensitivity (`0.014504` vs `0.002579 mV`) and lower MAE (`0.086738` vs `0.087485 mV`), whereas TFT has higher mean sensitivity (`0.00011264` vs `0.00007755 mV`), lower RMSE on ECG 553 (`0.162535` vs `0.163301 mV`), and lower MAE/RMSE dataset-wide (`0.109195` vs `0.113724 mV`).
7. **"A single ECG cannot establish dataset-wide mean collapse."** — **Verified as a general methodological principle, but OUTDATED/MISLEADING in this repo because dataset-wide collapse IS already established.**  
   *Evidence:* While true that `n=1` (ECG 553) cannot prove dataset-wide collapse, `reports/explainability/validation_damping/` already analyzed all `2,183` fold-9 ECGs and proved `100%` of records are damped (`<1.0` SD ratio, median `10.5%` / `5.0%`), with fold-9 forecasts occupying only `20`-D (CNN-LSTM) and `7`-D (TFT) subspaces.
8. **"The ECG-only explainability experiment cannot establish the benefits of demographic or patient-history conditioning."** — **Verified.**  
   *Evidence:* Both 60-epoch runs used `F0` (`static_dim=0`, `selected_features=[]`). Moreover, `TFTForecaster` ignores static inputs, and `FusionTFTForecaster` raises `ValueError` if `static_dim > 0`. Separate conditioning experiments would require `F1`/`F2` runs (as done only in the 500 Hz 5-epoch pilot, where demographics/history yielded `< 2 µV` shifts and failed to beat persistence).

---

## H. Professor's Potential Questions (16 Challenging Questions & Defensible Answers)

1. **Q: Why do Slides 11–32 and Slides 33–34 both call the model "CNN-LSTM" when one has 0.72M params (L1, 24 channels, 290 samples, 15,023 patients) and the other has 0.48M params (MSE, 12 channels, 300 samples, 1,500 patients)?**  
   **A:** They are two distinct model classes from separate experiments (`src/ptbxl_forecast/models/cnn_lstm.py` vs `results/cnn_lstm_fusion_tft_7s3s/source/.../models/cnn_lstm.py`). Mixing them under one label without an explicit protocol table on Slide 33 is a presentation flaw that must be corrected before defense; no quantitative comparison should be drawn between Slide 28 and Slide 34.
2. **Q: Why did your 60-epoch occlusion experiment include the final 100 ms (`9.90–10.00 s`) when Slides 2 and 6 proved it contains a `500 → 100 Hz` conversion artifact up to `0.15 mV`?**  
   **A:** The `cnn_lstm_fusion_tft_7s3s` study (`schema: 3`) predated/ran independently of the Phase 3 trimming rule (`D3.4`) and used untrimmed `700 → 300` windows on all `2,183` fold-9 records (including `4` defect records). On ECG 553 specifically, the stride-5 difference vs 500 Hz in `9.90–10.00 s` reaches `1.455 mV`. This is a disclosed incompatibility; results must not be merged with the `2.9 s` study.
3. **Q: Why did CNN-LSTM peak at epoch 5 and overfit for the remaining 55 epochs, while TFT peaked at epoch 38?**  
   **A:** Under `batch_size=4` and only `1,500` training patients (`1,731` records), the `484,848`-parameter CNN-LSTM (mostly in `Linear(128, 3600)`) memorized training-window noise (`train_mse` fell `0.994 → 0.849` while `val_mse` rose `1.063 → 1.093`). TFT has `21×` fewer parameters (`22,816`) and stronger inductive bias/regularization, converging more slowly without severe overfitting.
4. **Q: Your Slide 34 says "one record cannot establish collapse across patients", yet `validation_damping/` already shows 100% of fold-9 records have SD ratio < 1.0. Why hide that?**  
   **A:** That disclaimer was written for the single-record `explainability.tex` note before or separately from `validation_damping/analyze.py`, and was carried onto Slide 34 verbatim. Because `validation_damping/` is in the repo and shows median SD retention of `10.5%` (CNN-LSTM) and `5.0%` (TFT) across all `1,942` fold-9 patients, Slide 34 should be updated to report the dataset-wide damping distribution directly.
5. **Q: Why do both models collapse toward the training mean? Is it MSE optimization, the `hidden=16` bottleneck, or forecast horizon uncertainty?**  
   **A:** Our audit supports a **joint cause**: (1) **MSE optimization under beat-timing phase uncertainty** (as Phase 0 proved, timing jitter beyond `~1 s` causes pointwise MSE/MAE to favor amplitude shrinkage toward the conditional mean; indeed, CNN-LSTM's temporal SD halves from `0.0171 mV` in `0–1 s` to `0.0080 mV` in `2–3 s`), and (2) **extreme bottlenecking (`hidden=16`)**, which caps CNN-LSTM's forecast rank at `≤16` (observed 99%-variance SVD dim = `20` across 2,183 records; TFT = `7`). Importantly, running `epoch_60.pt` only raised ECG 553's SD retention to `19.4%` (CNN-LSTM) and `7.5%` (TFT), ruling out early stopping alone as the root cause.
6. **Q: Does masking a single limb lead (like `aVR`, where CNN-LSTM peaks) create physically impossible ECGs?**  
   **A:** Yes. By Einthoven/Goldberger laws (`aVR = -(I + II)/2`), replacing `aVR` alone while leaving `I` and `II` intact produces a `0.919 mV` algebraic violation on ECG 553. Single-lead occlusion measures the model's mathematical sensitivity to an off-manifold perturbation, not a physiologically realizable intervention. Future occlusion should mask the `8` independent leads or perturb `I` and `II` consistently across derived leads.
7. **Q: Why does CNN-LSTM put `99.99993%` of its occlusion sensitivity into the final `1.0 s` (`86.8%` in the final `100 ms`)?**  
   **A:** Because an unregularized, unidirectional 1-layer LSTM (`hidden=16`) over `350` pooled steps suffers exponential decay of earlier inputs' influence in its final hidden state `h_T`, and `AvgPool1d(2)` + `Conv1d` further concentrate local boundary sensitivity at `t=690..699`.
8. **Q: Why did TFT's patient-level recurrence jump from `0.6%` in the earlier report to `46.6%`?**  
   **A:** Not because the model changed—both numbers come from the exact same `patient_peaks.csv` of the 60-epoch maps! The old script (`validation_pair.py:18`) hardcoded `REFERENCE_START["fusion_tft"] = 20` (`0.20–0.30 s`) from the 2-epoch pilot's ECG 553 peak, which matched only `12/1,941` (`0.618%`) patients in the 60-epoch maps. Updating the reference to the 60-epoch ECG 553 peak (`6.90–7.00 s`, sample `690`) yielded `905/1,941` (`46.625%`).
9. **Q: If TFT beats CNN-LSTM on fold-9 MAE (`0.1092` vs `0.1137 mV`) with `21×` fewer parameters, why wasn't TFT used in the main Phase 10–17 study?**  
   **A:** In `study_v3_medium`, TFT took `3,630 s` (`~60.5 min`) for `60` epochs vs `570 s` (`9.5 min`) for CNN-LSTM—`6.4×` slower per epoch on CPU with only `1,500` training patients—making 6-seed × 9-fold CV infeasible on CPU. Moreover, TFT's MAE gain came from tracking slow DC/limb-lead offsets while retaining only `5.0%` temporal SD (`< 3%` on `V2–V6`), still losing to `L1 CNN-LSTM` (`0.0911 mV` fold-9 single model) in Phase 9.
10. **Q: Why did you choose ECG 553 out of 2,183 validation records? Is that cherry-picking?**  
    **A:** Audit evidence shows ECG `553` was NOT cherry-picked for favorable error—in fact, both models lose to the constant training-mean baseline on ECG `553` (`0.0867` / `0.0875` vs `0.0860 mV`). Rather, `553` was the lowest `ecg_id` (`min(ecg_id)`) in the 12-patient `pilot` validation cache (`854c862bdc7db347`), carried forward to the 60-epoch comparison for continuity.
11. **Q: Why did `FusionTFTForecaster` specify `MultiLoss([MAE()])` if training used `F.mse_loss`?**  
    **A:** `pytorch_forecasting.TemporalFusionTransformer` requires a `loss` object at initialization, but `train.py` bypasses Lightning's `step()` and directly calls `F.mse_loss(model(x, static), y)`. That unused `MAE()` attribute should be flagged as misleading dead configuration.
12. **Q: In the main study (Slides 23–28), why does your "best" `sn4`-gated CNN-LSTM still only retain ~28% peak-to-peak amplitude and break Einthoven's law in 19% of records?**  
    **A:** Under L1/MAE loss with beat-timing uncertainty, shrinking `sn4` via a per-lead sigmoid gate (`mean ~0.26`) hedges against mistimed QRS penalties; independent per-lead gating mixes `sn4` in different proportions on `I`, `II`, and `III/aV*`, breaking exact linear combinations. Predicting `8` independent leads or sharing the gate across limb leads resolves the latter.
13. **Q: Was there any patient, label, or future-window leakage anywhere in the three pipelines?**  
    **A:** No cross-split patient leakage was found: all splits strictly use official PTB-XL patient-disjoint folds (`1–8` train, `9` val, `10` test), scalers fit on `waves_train[:, :700]` only (`scaler_max_abs_diff = 0.0`), and `prior_diagnoses()` enforces `previous_date < date`. However, `213` records contain diagnostic SCP codes with `likelihood = 0.0` that `prior_diagnoses()` treats as present.
14. **Q: Was the contrastive objective actually broken (always zero) in the legacy study?**  
    **A:** No. In `archive/legacy_2ad3e68/src/train.py`, `contrastive_loss` is zero **only** on non-contrastive baseline runs (where `contrastive=False` by design, though `evaluate.py` still plots the zero panel). On `*_contrastive` runs, `nt_xent` actively computes gradients through the encoder and `projector` (verified in `audit/01_verify_architectures_and_code.py`), tripling runtime and degrading test MAE slightly.
15. **Q: Why does replacing a 100 ms interval with the preceding 100 ms mean (or 0.0 at t=0) serve as a valid baseline in ECG occlusion?**  
    **A:** Locally, the preceding `100 ms` mean preserves slow baseline drift (avoiding large DC step artifacts), unlike global zero-filling (`0.0`), except in interval `0` (`0.00–0.10 s`) where `0.0` in standardized units equals the training-history mean. Still, replacing a QRS complex with a flat `100 ms` plateau alters local high-frequency energy and can introduce small edge steps.
16. **Q: Can you claim anything about clinical utility or unseen test generalization for the 7s-to-3s explainability models?**  
    **A:** No. Fold 10 was never evaluated for the `7s3s` study (`0` test artifacts exist), no clinical endpoint was evaluated, and fold-9 forecasts retain only `5%–10.5%` temporal variability—far too damped for morphological/diagnostic interpretation.

---

## I. Recommended Corrections

### Must Fix Before Presentation
1. **Disclose the `7s3s` protocol & checkpoint epochs visibly on Slides 33–34:** State on Slide 33 that both models are from a separate `medium` `7s → 3s` MSE study (`1,500` training patients, `hidden=16`, `P0/F0`, untrimmed `300`-sample target, `2,183` fold-9 records) and visibly label the selected checkpoints as **epoch 5 (CNN-LSTM)** and **epoch 38 (TFT)** (not `"60-epoch checkpoints"`).
2. **Update Slide 34 to include the already-computed dataset-wide damping results (`validation_damping/summary.csv`):** Replace *"One record cannot establish ... collapse across patients"* with the verified fold-9 finding across `2,183` ECGs / `1,942` patients (median SD retention `10.5%` CNN-LSTM, `5.0%` TFT; `100% < 1.0`), and include the fold-9 MAE comparison vs constant training mean (`0.1144` vs `0.1137` CNN-LSTM, `0.1092` TFT).
3. **Regenerate `medium/comparison/.../recurrence.csv`:** Fix `validation_pair.py` so `REFERENCE_START` is not hardcoded to `fusion_tft: 20` (`0.6%`), ensuring saved artifacts match the `46.6%` (`905/1,941`) figure reported in `explainability.tex` and Slide 33.

### Should Fix If Time Permits
4. **Fix `TFTForecaster` silent static-conditioning bug (`models/tft.py`)** and remove misleading `MultiLoss([MAE()])` in `FusionTFTForecaster` (`models/fusion_tft.py:28`) or train with L1.
5. **Add a log-scaled or dual-scale companion panel** for TFT's occlusion heatmap in `ecg_553_occlusion_60epoch.png` (keeping the shared linear panel for fair magnitude comparison, while making TFT's distributed pattern legible).
6. **Restore `tools/{explain_forecast_pair.py,validation_pair.py}` to the working tree** so `regenerate.py` does not rely on `git show <commit>`, and replace hardcoded absolute `cache` paths in `run.json` / `provenance.json` with relative paths.
7. **Filter `likelihood > 0` in `scp_codes` parsing** (`preprocessing.py`, `src/ptbxl_forecast/data.py`) and fix unweighted batch loss averaging in `src/ptbxl_forecast/training.py`.

### Future Research
8. **Run temporal occlusion / gradient saliency comparison on the actual Phase 17 `sn4`-gated `CNN-LSTM` (`hidden=128`, `L1`, `700 → 290`)** alongside an `L1`-trained `TFT`/`PatchTST` on the full `15,023`-patient cohort.
9. **Test lead-consistent occlusion** (masking only the 8 independent leads or propagating Einthoven/Goldberger constraints) and **demographic/patient-history conditioning (`F1`/`F2`)** on the full cohort with `FusionTFT` or `PatchTST`.

---

## J. Final Verdict

**Verdict: Requires corrections before presentation.**

**Concrete Evidence:**
- Every numerical statistic, occlusion matrix (`max diff ≤ 2.03 × 10⁻⁹ mV`), patient-recurrence count (`1,795/1,941` and `905/1,941`), forecast damping ratio (`9.5%` and `3.4%` on ECG 553; `10.5%` and `5.0%` median across `2,183` fold-9 ECGs), and baseline score (`0.086033 mV` on ECG 553; `0.114353 mV` fold-9) is **100% mathematically verified** from the raw waveforms, checkpoints, and saved artifacts (`audit/outputs/01–06`).
- However, the current presentation and explainability report cannot be presented without revisions because: (1) Slides 33–34 present a `hidden=16`, `1,500`-patient, `MSE`-trained, untrimmed `300`-sample `"CNN-LSTM"` under the same name as the Phase 9–17 `hidden=128`, `15,023`-patient, `L1`-trained, `290`-sample `"CNN-LSTM"` without disclosing the incompatibility; (2) Slide 33 and Figure 1 label the checkpoints `"60 epochs"` while visibly omitting that **epoch 5** and **epoch 38** were used; (3) Slide 34 and `explainability.tex` state that dataset-wide collapse cannot be concluded from ECG 553 while omitting `reports/explainability/validation_damping/summary.csv` already proving `100%` fold-9 damping; and (4) `medium/comparison/.../recurrence.csv` still contains the stale `0.6%` TFT pilot-reference number.

---

## Appendix: Audit Scripts, Outputs, Figures, and Commands

All audit files are isolated in `/Users/omarfaruk/Project/ptbxl-patient-conditioned-ecg-forecasting/audit/`:
- Scripts: `01_verify_architectures_and_code.py`, `02_verify_dataset_and_leakage.py`, `03_verify_training_and_checkpoints.py`, `04_verify_temporal_occlusion_and_ecg553.py`, `05_verify_dataset_wide_damping_and_baselines.py`, `06_audit_reports_and_pptx.py`.
- Outputs: `audit/outputs/{01_architectures.json,02_dataset_leakage.json,03_checkpoints.json,04_ecg553_occlusion.json,audit_cnn_lstm_sensitivity_mV.csv,audit_fusion_tft_sensitivity_mV.csv,05_dataset_wide.json,05_lead_breakdown.csv,06_report_pptx_audit.json}`.
- Figures: `audit/figures/{01_training_curves_60epoch.png,02_validation_damping_distributions.png,03_per_lead_damping_and_mae.png}`.
