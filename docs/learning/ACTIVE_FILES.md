# Active files

A file is listed as active when a driver calls it, a result names it, or it contributes to a presentation figure. A source hash can establish which version was saved. The function calls establish which parts of that version the run used.

## Entry points

These are reading references. Several entry points train models, write outputs or attempt to open the test fold.

| Entry point | What it calls and what it produces |
|---|---|
| [scripts/download_ptbxl.py](../../scripts/download_ptbxl.py) | Downloads and verifies dataset files. The [shell](../../scripts/download_ptbxl.sh) and [PowerShell](../../scripts/download_ptbxl.ps1) scripts provide alternate setup entry points. [phase1_5_verify_data.py](../../research/phase1_5_verify_data.py) produces the integrity report. |
| [phase9_models.py](../../research/phase9_models.py) | `job` builds a family model, uses Phase 8 splits and the shared trainer, and writes development predictions and run metadata. Its scoring functions feed later phases. |
| [phase10_objectives.py](../../research/phase10_objectives.py) | `stage_sn4` prepares the history-only forecasts, and stages A–C study alternative objectives. It reuses Phase 9 plain-model predictions and Phase 6 scores. |
| [run_12_18.py](../../research/run_12_18.py) | Combines run specifications from Phases 12, 16 and 18 and calls `phase11_tuning.run_many` → `train_config`. It then invokes the Phase 16 manifest builder and the Phase 12, 13–15 and 18 analyses. |
| [phase16_final.py](../../research/phase16_final.py) | `specs` provides the frozen training recipes to the queue. `main` reads completed runs and records weight and preprocessing hashes in the final manifest. |
| [phase17_test.py](../../research/phase17_test.py) | `verify_manifest` checks weights and fitted pipelines. `main` opens fold 10 through the guard, scores the frozen models and baselines, then saves the test tables and record scores. Calls Phase 0 through Phase 10 for `sn4`, Phase 9 for score helpers, and the shared modules below. |
| Historical `tools/run_validation_pair.sh` | At Git revision `864a17e`, calls `src/pipeline.py train/evaluate` and `tools/validation_pair.py compare/occlude`. [The saved pipeline](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/pipeline.py) is local. The historical tool files can be read with `git show 864a17e:tools/run_validation_pair.sh` and analogous paths. |
| [build_presentation.py](../../reports/presentation/build_presentation.py) and [build_explainability_slides.py](../../reports/presentation/build_explainability_slides.py) | Assemble the 34-slide and updated 35-slide decks. The first uses [pptx_writer.py](../../reports/presentation/pptx_writer.py) and prebuilt figures. The second reads the first PPTX, explainability tables and images. |

The package command `ptbxl-forecast` and `python -m ptbxl_forecast` lead to [cli.py](../../src/ptbxl_forecast/cli.py), which exposes `config` and `env`. The research scripts are the experiment entry points. See [pyproject.toml](../../pyproject.toml) and [__main__.py](../../src/ptbxl_forecast/__main__.py).

## Shared source behind the frozen main models

| Files | Role |
|---|---|
| [config.py](../../src/ptbxl_forecast/config.py), [data.py](../../src/ptbxl_forecast/data.py), [quality.py](../../src/ptbxl_forecast/quality.py) | Resolve settings, read physical waveforms and enforce fold access, clean records and trim the conversion artifact. |
| [splits.py](../../src/ptbxl_forecast/splits.py), [leakage.py](../../src/ptbxl_forecast/leakage.py), [phase8_validation.py](../../research/phase8_validation.py) | Patient-disjoint splits, internal holdout and development fold selection. Phase 8's `split_rows` is reused for final training. |
| [preprocessing.py](../../src/ptbxl_forecast/preprocessing.py), [phase0_feasibility.py](../../research/phase0_feasibility.py), [phase10_objectives.py](../../research/phase10_objectives.py) | Prepare slow/residual channels and the history-only repeat-beat `sn4` forecast. |
| [models/__init__.py](../../src/ptbxl_forecast/models/__init__.py), [gated_baseline.py](../../src/ptbxl_forecast/models/gated_baseline.py), [cnn_lstm.py](../../src/ptbxl_forecast/models/cnn_lstm.py) | Expose the models. The gated model and the plain L1 reference use separate classes. |
| [phase11_tuning.py](../../research/phase11_tuning.py), [training.py](../../src/ptbxl_forecast/training.py), [losses.py](../../src/ptbxl_forecast/losses.py), [seeding.py](../../src/ptbxl_forecast/seeding.py) | Construct and fit the chosen model, control training randomness, keep the best holdout weights and predict in batches. |
| [metrics.py](../../src/ptbxl_forecast/metrics.py), [stats.py](../../src/ptbxl_forecast/stats.py), [phase9_models.py](../../research/phase9_models.py) | Score each forecast, combine results by patient, and compare runs with uncertainty intervals. |

The main stack uses NumPy and pandas for arrays and tables, WFDB for signals, SciPy for signal processing, NeuroKit2 for beat detection, PyTorch for training, and OmegaConf for configuration. See the [package dependencies](../../pyproject.toml) and [lockfile](../../uv.lock).

## Source behind the other presentation results

| Scope | Files |
|---|---|
| Data and feasibility | In [research/](../../research/), `phase0_figures.py` plots Phase 0 results. `phase2_dataset.py`, `phase3_quality.py`, `phase3_cleaned_dataset.py`, `phase3_edge_artifact.py` and `phase4_leakage.py` write the dataset, quality and leakage evidence. |
| Preprocessing, evaluation and learning curves | `phase5_signal_level.py`, `phase5_ridge.py`, `phase5_cnn.py`, `phase5_replication.py`, `phase5_figures.py`, `phase6_metrics.py`, `phase7_data_efficiency.py`, `phase8_validation.py`. The package's `features.py`, `augment.py`, `models/ridge.py` and `models/cnn.py` support these comparisons. |
| Family comparisons | `phase9_models.py` also uses the package's `models/cnn.py`, `models/lstm.py`, `models/patchtst.py` and `models/transformer.py`. |
| Robustness, error analysis and ablations | [phase12_robustness.py](../../research/phase12_robustness.py), [phase13_15_analysis.py](../../research/phase13_15_analysis.py), [phase18_ablations.py](../../research/phase18_ablations.py). Phase 13 also imports `limb_residual` from Phase 5. |
| Presentation figures | [charts.py](../../reports/presentation/charts.py) plots report values and recomputes figures from out-of-fold predictions. [explain.py](../../reports/presentation/explain.py) makes the main-study saliency and decomposition charts. [measure_compute.py](../../reports/presentation/measure_compute.py) benchmarks the model architectures. |
| ECG 553 training and validation | Under the [source snapshot](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/), follow `pipeline.py` → `config.py`, `data.py`, `preprocessing.py`, `train.py` and `evaluate.py`. The model factory in `models/__init__.py` selects `models/cnn_lstm.py` or `models/fusion_tft.py`. Scoring uses `metrics.py` and `morphology.py`. Fusion TFT wraps the PyTorch Forecasting implementation. |
| ECG 553 and fold-9 figures | Historical `tools/validation_pair.py` calls masking code from `tools/explain_forecast_pair.py`. [regenerate.py](../../reports/explainability/ecg_553_60epoch/regenerate.py) reads that original masking code from Git, checks the saved artifacts and writes the ECG 553 sensitivity and recurrence outputs. [verify_forecast.py](../../reports/explainability/ecg_553_60epoch/verify_forecast.py), [analyze.py](../../reports/explainability/validation_damping/analyze.py) and [make_ecg553_waveform_plot.py](../../reports/presentation/make_ecg553_waveform_plot.py) use the saved predictions and scaler for fidelity and damping. |

## Other code you can leave for later

- `research/phase1_benchmarks/`, `research/phase1_5_benchmarks/`, `tracking.py`, `logs.py` and `provenance.py` support setup, timing, tracking and environment checks. The final phase scripts use direct result files and manifests. The README's general `tracking.Run` description does not describe the Phase 16/17 entry path.
- The ECG-only CLI imports `fixtures.py`, `study.py`, `report.py` and `leakage_audit.py` for other stages. `compare.py`, `visualize.py` and `feature_selection.py` support those stages. The selected run records show training and validation through the P0/F0 path. They do not establish use of static-feature selection or full-mode test evaluation.
- The snapshot also carries `preparation.py`, `preprocessing_diagnostics.py`, `research.py`, `run_tests.py`, `status.py` and the older flat `models.py`. No selected output traces to those modules. The factory exposes alternate LSTM, PatchTST and plain TFT implementations, including `models/PatchTST_32.py` in the snapshot inventory. The selected forwards are CNN-LSTM and Fusion TFT.
- [tests/](../../tests/) checks software behavior. [audit/](../../audit/) documents later checks of existing runs and files. [REPOSITORY_MAP.md](REPOSITORY_MAP.md) lists archives, local remnants and limits on what can be verified.
