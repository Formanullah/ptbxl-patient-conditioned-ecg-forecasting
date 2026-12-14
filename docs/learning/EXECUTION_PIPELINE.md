# From one ECG to the reported result

## Main experiment

```mermaid
flowchart TD
    A["PTB-XL metadata and 100 Hz WFDB records"] --> B["Select official folds and apply fixed cleaning"]
    B --> C["Development folds 1–9"]
    C --> D["700 history samples → causal decomposition and repeat-beat forecast"]
    D --> E["Train and select on development patients"]
    E --> F["Freeze six gated and six plain models with their fitted pipelines"]
    B --> G["Test fold 10"]
    F --> H["Verify file hashes and evaluate once"]
    G --> H
    H --> I["Per-record scores → patient means → test tables"]
    I --> J["Slide 27"]
```

**Before final training.** Phase 0 tests simple repeat-beat forecasts. Phases 1.5–4 check data integrity, cleaning and patient separation. Phases 5–9 choose the preprocessing, score suite and development protocol and compare five model families. Phase 10 supplies the baseline array `.cache/data/phase10/sn4_dev.npy` used by the final training queue. Its `stage_sn4` checks the forecasts against the Phase 6 score cache. Phases 11 and 12 compare hidden sizes, leading to the freeze of hidden size 128. [Phase 6 driver](../../research/phase6_metrics.py) · [Phase 10 driver](../../research/phase10_objectives.py) · [Decision D12.1](../../reports/DECISION_LOG.md)

1. **Find a recording.** In `PTB-XL/ptbxl_database.csv`, an ECG ID links a patient, official fold and `filename_lr`. The loader reads WFDB physical signals in millivolts. One ten-second record has shape 1,000 × 12. The official SCP statement table helps interpret labels for analysis. Phase 1.5 saved its integrity checks. [Loader](../../src/ptbxl_forecast/data.py) · [Integrity results](../../reports/phase1_5_data/integrity.json)
2. **Choose people and clean records.** `load_dataset` guards fold 10, computes defect flags on the full record, removes failing records and then trims the last ten samples. The fixed exclusion criteria cover dropout, clipped plateaus and inconsistent limb leads. Development goes from 19,601 to 19,571 records. The remaining 990 samples split at 700. Samples 0–699 are history, 700–989 are the target. [Quality rules](../../src/ptbxl_forecast/quality.py) · [Counts by fold](../../reports/phase3_quality/table_cleaned_counts.csv)
3. **Choose training and validation rows.** For a fold-9 screen, folds 1–8 supply the training pool. `split_rows` sets aside 20% of pool patients (seed 0) to choose when to stop. Fold 9 evaluates the resulting model. Cross-validation rotates the evaluation fold through 1–9. For final training, the driver passes `k=10` to this function with **development data only**. All development folds contribute to the pool, 15,592 records contribute gradient updates, and there are zero evaluation rows in that training call. [Split logic](../../research/phase8_validation.py) · [Final training record](../../reports/phase16_final/REPORT.md)
4. **Build the input.** A causal 0.67 Hz filter extracts a slow signal from each historical lead. Subtracting it leaves the residual. Together these make 24 channels and retain the original waveform. Independently, `_sn4` estimates a period from historical beats and repeats an average of up to four previous cycles. `pack_baseline` carries this 290 × 12 forecast in extra channels. The model splits those channels back out. No true future beat times enter the forecast. [Transforms](../../src/ptbxl_forecast/preprocessing.py) · [sn4 wrapper](../../research/phase10_objectives.py) · [Period and seasonal functions](../../research/phase0_feasibility.py)
5. **Make and train a forecast.** Two strided convolutions compress the 700 historical steps to 175. The LSTM summarizes them. Two heads use its last state to predict a correction and a gate between zero and one for each future time and lead. The output is `gate × sn4 + correction`. The plain reference uses one forecast head. AdamW updates the weights to reduce absolute error (L1) against raw future mV. Five epochs without sufficient holdout improvement trigger early stopping. The loop restores the best retained state. [Network](../../src/ptbxl_forecast/models/gated_baseline.py) · [Training loop](../../src/ptbxl_forecast/training.py)
6. **Freeze the choice.** The queue calls Phase 11's trainer with Phase 16's specifications and saves weights and fitted input pipelines. Phase 16 then records filenames, hashes and settings for both six-seed arms. The same queue runs development analyses. The test is a separate entry point. [Queue](../../research/run_12_18.py) · [Manifest](../../reports/phase16_final/MANIFEST.json)
7. **Read the final result.** Phase 17 checks the hashes, uses the one-time lock and loads fold 10 with explicit permission in the config. It computes the median-history flat baseline and sn4, scores each seed, then averages each arm's six **waveforms** and scores that ensemble. It saves record scores and averages records within each patient before averaging patients. A second table gives differences between **mean individual-run scores**, with intervals that resample runs and patients. These two tables answer different questions. [Test driver](../../research/phase17_test.py) · [Ensembles](../../reports/phase17_test/table_test.csv) · [Between-run comparisons](../../reports/phase17_test/table_test_comparisons.csv)

**How to read the four scores.** MAE compares voltage at matching times. DTW-MAE allows small time shifts when matching waveform points. Template MAE compares the shapes of beats centered on their peaks. Timing error uses the distance to the nearest beat in both directions. It assigns a 300 ms penalty when only one waveform contains detected beats. Under the study's comparison rule, the interval for the MAE difference must show an improvement and none of the other three intervals can show a clear worsening. [Metrics](../../src/ptbxl_forecast/metrics.py) · [Comparison rule](../../src/ptbxl_forecast/stats.py)

## ECG 553 comparison

```mermaid
flowchart LR
    A["100 Hz records"] --> B["Medium cohort and training-history scaler"]
    B --> C["ECG-only CNN-LSTM and Fusion TFT"]
    C --> D["Best validation epochs 5 and 38"]
    D --> E["Fold-9 predictions and 100 ms masking maps"]
    E --> F["ECG 553 sensitivity and patient recurrence"]
    E --> G["Waveform damping and baseline errors"]
```

The historical shell driver selected medium mode. Its `forecast` branch trained both models and evaluated their best checkpoints. Its `occlude` branch produced validation maps. The saved loader selects patients by official folds, indexes the 100 Hz WFDB files through the metadata, verifies checksums, and caches train and validation waveforms. The dataset makes one 700 → 300 window per record. P0 keeps raw waveform shape, then applies the per-lead training-history scaler. Both networks minimize squared error in standardized units. Validation predictions are converted back to mV. Checkpoints are chosen by patient-average MAE with RMSE as the tie-breaker. [Cohort](../../results/cnn_lstm_fusion_tft_7s3s/medium/cohort.json) · [Loader](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/data.py) · [Training](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/train.py) · [Evaluation](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/evaluate.py)

For each of 12 leads and 70 windows, replace ten history samples with that lead's previous-window mean (zero in standardized units for the first window). Measure the average absolute change in the **entire forecast**. This produces 840 sensitivities per model and ECG. For recurrence, average maps for each patient, locate each patient's largest cell and compare its time window with ECG 553's. Damping uses the saved, unmasked forecasts and compares their temporal spread with the observed future. [Masking and recurrence](../../reports/explainability/ecg_553_60epoch/regenerate.py) · [Damping calculation](../../reports/explainability/validation_damping/analyze.py)
