# PTB-XL waveform forecasting

Observe 7 seconds and predict the remaining 3 seconds of a native 100-Hz,
twelve-lead ECG. This is within-record waveform forecasting, not clinical
longitudinal prediction.

## Active study — CNN-LSTM and Temporal Fusion Transformer

Both models take the first seven seconds of a 12-lead ECG and forecast the
last three seconds. The initial comparison uses raw ECG history (P0) and no
patient metadata (F0). Both models use the same training-only per-lead
standardization, patients, unfiltered future targets, normalized MSE training
objective and validation patient-macro MAE for checkpoint selection. Patient-macro
MAE gives each validation patient equal weight across their ECGs.

* **CNN-LSTM** learns short waveform patterns with temporal convolutions, applies
  average pooling, and feeds the resulting sequence to an LSTM. Its final
  hidden state drives a direct 300-sample forecast for every lead.
* **TFT** uses the PyTorch Forecasting Temporal Fusion Transformer
  (CLI name `fusion_tft`). It learns weights for the 12 observed leads,
  processes them with a recurrent encoder, and uses a recurrent decoder and
  causal attention to predict each future step. The decoder's only input
  variable is the known forecast time. The legacy CLI name `tft` selects a
  simplified transformer encoder. The older `notebooks/TFT.ipynb` trains a
  library TFT with five seconds of history on a different cohort.

### Reproduce the paired run

Run from the project root with the virtual environment active and PTB-XL v1.0.3
under `PTB-XL/`. The paired configuration is `configs/cnn_lstm_tft.yaml`.
Training prints the run names. To continue a saved run, add `--resume` to its
training command.

```sh
python -m pip install -r requirements.txt
cfg=configs/cnn_lstm_tft.yaml
python src/pipeline.py train --config "$cfg" --model cnn_lstm
python src/pipeline.py train --config "$cfg" --model fusion_tft
python src/pipeline.py evaluate --config "$cfg" --run cnn_lstm_P0_F0_lr0.0005_h16_e2 fusion_tft_P0_F0_lr0.0005_h16_e2
PYTHONPATH=src python tools/explain_forecast_pair.py --runs cnn_lstm_P0_F0_lr0.0005_h16_e2 fusion_tft_P0_F0_lr0.0005_h16_e2
```

The real-data pilot trained for two epochs on 42 ECGs from 32 patients and
validated on 13 ECGs from 12 different patients. Both selected epoch 2.
These values document the initial pipeline check.

| Validation metric | CNN-LSTM | TFT |
| --- | ---: | ---: |
| Patient-macro MAE (mV) | 0.10335 | 0.10648 |
| Pooled RMSE (mV) | 0.19221 | 0.19533 |
| Trainable parameters | 484,848 | 22,816 |

### Explain the two forecasts

The explanation command selects the lowest validation ECG ID by default.
Pass `--ecg-id ID` to inspect another validation record. It verifies each
restored forecast against the saved evaluation before explaining it.

1. **Actual and predicted waveforms**. Inspect `forecasts.png` for timing,
   amplitude and smoothing on all 12 leads.
2. **Temporal occlusion for both models**. For each lead, replace one
   nonoverlapping 100 ms history window with that lead's mean over the preceding
   100 ms. The first window uses the training mean. Keep all other inputs fixed.
   The heatmap shows the mean absolute change across the 300 × 12 forecast
   values, in mV, with one color scale for both models. The CSV also reports
   signed change in MAE against the true future. A positive value means masking
   increased error. These measurements describe sensitivity to this replacement.
3. **TFT's internal weights**. For each history sample,
   `tft_native_weights.csv` gives the relative weights assigned to the 12 leads
   and the attention paid to that sample averaged over forecast steps and heads.
   Compare these patterns with the masking results. The two measurements answer
   different questions.

Outputs are under `results/cnn_lstm_fusion_tft_7s3s/pilot/` in `metrics/` and
`explanations/`.

### Run the 60-epoch comparison

From the repository root, run these commands in order. The script defaults to
the project's `.venv/bin/python`. Set `PYTHON_BIN` to use another prepared
environment, for example on a CUDA machine.

```sh
# Train both models, evaluate their best checkpoints, and compare validation errors.
bash tools/run_validation_pair.sh forecast medium

# Mask each observed lead and time interval on every validation ECG.
bash tools/run_validation_pair.sh occlude medium
```

The configured seed selects 1,731 training ECGs from 1,500 patients in folds
1–8. Fold 9 contributes 2,183 ECGs from 1,942 patients. The `medium/comparison/`
folder under the study results contains the following files.

| File | Interpretation |
| --- | --- |
| `overall.csv` | Best epoch, patient-macro MAE and pooled RMSE for each model |
| `by_lead.csv` | Pooled MAE and RMSE for each of the twelve leads. A negative TFT-minus-CNN-LSTM difference favors TFT. |
| `patient_peaks.csv` | Peak lead and time window after averaging the occlusion maps over each patient's ECGs. Time is the start sample at 100 Hz. |
| `recurrence.csv` | Counts and percentages of other patients whose strongest window matches the ECG 553 pilot pattern, per model and for both models in the same patient |
| `record_maps/` | Resumable per-ECG arrays for forecast change and signed change in MAE, with lead names and window start samples |

The timing criterion is fixed before running the 60-epoch models. For CNN-LSTM
it is 6.90–7.00 s and for TFT it is 0.20–0.30 s. The `timing_match` row accepts
any lead. The `timing_and_aVR_match` row also requires lead aVR. A tie across
windows cannot establish a unique peak time. All patients receive an occlusion
map and the recurrence percentage excludes the reference patient, leaving
1,941 other patients. These are
descriptive fold-9 results. Fold 10 is reserved for final testing.

Rerun the same command after interruption. Training resumes from the last saved
epoch and occlusion reuses completed ECGs. For an end-to-end check using the
small cohort and two epochs, substitute `pilot` for `medium` in both commands.

The historical four-condition final-test command below uses a separate selection
protocol.

## Original recurrent study

```sh
python src/pipeline.py screen --mode medium
python src/pipeline.py tune --mode medium
python src/pipeline.py features --mode medium
python src/pipeline.py full --mode full
python src/pipeline.py final-test --mode full --enable-final-test
python src/pipeline.py report --mode full
python src/pipeline.py export --mode full
```

Screening uses 1,500 training patients and all official validation patients, with
60-epoch controlled model/filter and F0/F1 comparisons. Tuning uses the predefined
learning rates. Feature selection is a separate expanded-metadata extension using
training-only mRMR and grouped validation permutation importance; all 12 leads stay.

Full training uses all official train/validation patients and four matched
120-epoch conditions: LSTM/CNN-LSTM × raw/causally filtered history. Each filter
pair shares features, hyperparameters, raw-input scaler and raw-mV target.
Full training requires CUDA unless `allow_full_cpu` is explicitly enabled.
The final-test command requires the frozen four-condition selection; its ledger
reuses completed results and resumes interrupted conditions without retuning.
ARIMA and contrastive training are not part of this primary workflow.

Use `--resume` for interrupted runs. A completed run can be reused only after its
scientific signature matches. Changed cohort/model/source/settings require a new
study or experiment identity. Raw-source caches live under `data/study_v3`; new
results, checkpoints, figures and manifests live under `results/<study_id>/`.

## Notebook: local or Colab

Open `notebooks/PTBXL_Full_Colab_GPU.ipynb` in Jupyter or VS Code and select
the Python kernel with this project's dependencies. On Windows, use
`.venv\Scripts\python.exe` if you already have the project environment. The
notebook finds the project root automatically when you start it there or under
`notebooks/`. Otherwise set `LOCAL_PROJECT_DIR` in the first cell. Set
`LOCAL_DATA_ROOT` if the dataset is outside the project's `PTB-XL/` folder.
Local runs do not mount Google Drive. By default they save caches in
`data/study_v3/` and outputs in `results/<study_id>/`.

In Colab, set `DRIVE_PROJECT` or upload the source ZIP and choose Drive data
or the official PhysioNet download of `records100` only. Both environments
start in pilot mode. The first cell controls patient counts for pilot and
medium screening; use a new `STUDY_ID` when changing the cohort. Section 4
shows the resulting ECG and patient counts, including reserved test metadata.
Full mode uses the official full cohorts and requires CUDA unless explicitly
enabled on CPU. Results are exported as `PTBXL_Research_Results.zip`.

## Results and verification

The [CPU pilot report](docs/RESULTS.md) covers six two-epoch runs on 339 training
and 81 validation ECGs. Fold 10 remained unopened. All 26 acceptance tests
passed, and an isolated kernel executed all 11 notebook code cells on synthetic
data. Synthetic checks also exercised screening, tuning, both feature-selection
methods, and final-test locking. A checksum-verified official download and WFDB
decode were tested for one 100-Hz record.

The published pilot report describes that specific run. To verify a later
experiment, use its saved configuration, checkpoint and validation receipts.
Pilot and synthetic scores do not rank the research conditions.

The shared CLI is `src/pipeline.py`; the notebook calls the same experiment code.
See [methodology](docs/METHODOLOGY.md), [equations](docs/EQUATIONS.md), and the
[data dictionary](docs/DATA_DICTIONARY.md). The [historical archive](archive/legacy_2ad3e68/README_ARCHIVE.md)
explains earlier protocols and which old reports lack supporting artifacts.
