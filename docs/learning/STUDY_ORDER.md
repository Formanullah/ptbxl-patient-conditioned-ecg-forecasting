# Study order

Read the named functions first. Start with the [main pipeline](EXECUTION_PIPELINE.md) and keep the [fold-10 table](../../reports/phase17_test/table_test.csv) open as you go.

## Essential for the main study

| Order | Python file and what to read | Question to answer aloud |
|---|---|---|
| 1 | [data.py](../../src/ptbxl_forecast/data.py) · `load_dataset`, `split_folds`, `_guard` | How does a raw 1,000 × 12 record become 700 history and 290 target samples? What protects fold 10? |
| 2 | [phase8_validation.py](../../research/phase8_validation.py) · `split_rows` | What is the difference between the internal patient holdout, an evaluation fold and the final test fold? |
| 3 | [preprocessing.py](../../src/ptbxl_forecast/preprocessing.py) · `decompose`, `Pipeline`, `pack_baseline` | Why do 12 leads become 24 waveform channels? Where does the extra forecast come from? |
| 4 | [phase10_objectives.py](../../research/phase10_objectives.py) · `_sn4` | How do earlier beats supply a usable future guess without seeing the target? Follow `estimate_period` and `seasonal` in [phase0_feasibility.py](../../research/phase0_feasibility.py) for the calculation. |
| 5 | [gated_baseline.py](../../src/ptbxl_forecast/models/gated_baseline.py) · `forward` | What do the convolution, LSTM, gate and correction each contribute? What happens when the gate is near zero? |
| 6 | [phase11_tuning.py](../../research/phase11_tuning.py) · `BASE`, `train_config` | Where are the model width, batch size and learning rate chosen? Which rows fit the input pipeline? |
| 7 | [training.py](../../src/ptbxl_forecast/training.py) · `train_forecaster` | How does L1 change the weights? Which epoch's weights are kept, and which patients decide this? |
| 8 | [metrics.py](../../src/ptbxl_forecast/metrics.py) · `evaluate` | Why can a flat forecast have lower MAE than a sharp forecast that is slightly late? Explain how DTW, template MAE and timing reveal different errors. |
| 9 | [stats.py](../../src/ptbxl_forecast/stats.py) · `patient_macro`, `compare_runs` | Why average records within patients? What does the bootstrap resample, and what counts as “beats”? |
| 10 | [phase16_final.py](../../research/phase16_final.py), then [phase17_test.py](../../research/phase17_test.py) · `specs`, `verify_manifest`, `main` | Which files were frozen? Why did hidden 128 reach test? Why are scoring the mean waveform and averaging six run scores different? |

**Practice explaining one result.** Find the final and `sn4` rows in the test table. The final ensemble has lower MAE and lower DTW-MAE. The repeat-beat forecast has lower template and timing errors. Follow those same metrics into the [comparison table](../../reports/phase17_test/table_test_comparisons.csv). Explain why the two tables report different kinds of estimates.

## Essential if you defend the ECG 553 slides

1. Read `ECGDataset.__getitem__` in the [snapshot data loader](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/data.py), then `epoch` and the checkpoint selection in [snapshot train.py](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/train.py). Explain the 700 → 300 window, P0/F0 and why 60 trained epochs gave two different selected epochs.
2. Skim the two forward passes in [snapshot CNN-LSTM](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/models/cnn_lstm.py) and [snapshot Fusion TFT](../../results/cnn_lstm_fusion_tft_7s3s/source/467dae752d5b534e/models/fusion_tft.py). Identify the incoming waveform and outgoing forecast shape. The historical name “TFT” on the slide refers to this Fusion TFT wrapper.
3. Read the map and patient-count logic in [regenerate.py](../../reports/explainability/ecg_553_60epoch/regenerate.py). Read `occlude` in the historical tool with `git show 864a17e:tools/explain_forecast_pair.py`. Explain what changes in one mask, why there are 840 cells and how multiple records from one patient contribute to one vote.
4. Read [verify_forecast.py](../../reports/explainability/ecg_553_60epoch/verify_forecast.py) and [validation_damping/analyze.py](../../reports/explainability/validation_damping/analyze.py). Explain the difference between a sensitive forecast, a forecast close to the observed voltage on average and a forecast with realistic variation.

## Optional reading by question

- **Why these exclusion rules?** Read [quality.py](../../src/ptbxl_forecast/quality.py) with the [Phase 3 report](../../reports/phase3_quality/REPORT.md).
- **What did the simpler model or other families do?** Read [cnn_lstm.py](../../src/ptbxl_forecast/models/cnn_lstm.py) and `job` in [phase9_models.py](../../research/phase9_models.py). The [Phase 9 report](../../reports/phase9_models/REPORT.md) is enough for the headline comparisons.
- **Why keep the gate, hidden size and decomposition?** Read [phase12_robustness.py](../../research/phase12_robustness.py), [phase18_ablations.py](../../research/phase18_ablations.py) and decisions D12.1 and D18.1 in the [decision log](../../reports/DECISION_LOG.md).
- **How did the numbers reach a slide?** Start with [RESULTS_TRACEABILITY.md](RESULTS_TRACEABILITY.md). Open the presentation code only for the figure or table you care about.
