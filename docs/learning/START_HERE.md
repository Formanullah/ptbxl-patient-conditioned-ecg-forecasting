# Start here

Given seven seconds of ECG, how well can we predict the next few seconds across all 12 leads? A model can achieve low average voltage error with a smooth forecast that misses a sharp heartbeat. That observation explains the final model's design and why the study also measures beat shape and timing.

| Question | Main study · slides 1–32 | ECG-only comparison · slides 33 onward |
|---|---|---|
| What does one model see? | 700 time steps from one ECG. The network gets slow and residual signals plus a forecast made from its history. | 700 time steps from one ECG, standardized per lead. P0 means unfiltered. F0 means no extra patient features. |
| What does it predict? | 290 future samples per lead (2.9 s). The last 10 samples of the original record were trimmed. | 300 future samples per lead (3 s). |
| Which models? | Final gated CNN-LSTM and plain CNN-LSTM reference, hidden size 128. Flat and repeat-beat baselines. | Smaller CNN-LSTM and Fusion TFT, hidden size 16. |
| Where is the evidence? | Six-seed ensembles on 2,198 cleaned fold-10 ECGs from 1,904 patients. [Test table](../../reports/phase17_test/table_test.csv) | Best checkpoints from 60-epoch training runs on 1,500 patients. Fold-9 validation and an individual example, ECG 553. [Run provenance](../../reports/explainability/ecg_553_60epoch/provenance.json) |

**The result to remember.** The final ensemble reached 0.0850 mV mean absolute error (MAE) and 110 ms beat-timing error. Repeating earlier beats gave a higher MAE of 0.1239 mV but better timing at 88 ms. The final model passed the project's comparison rule against the plain CNN-LSTM and the flat line. The repeat-beat baseline kept its advantage in timing and beat shape. [Test comparisons](../../reports/phase17_test/table_test_comparisons.csv)

**What “patient” means here.** Patient IDs keep a person's records together when splitting data and computing averages. Both the frozen model and the separate ECG-only comparison use inputs derived from the observed ECG. Age and diagnosis are used to describe errors in the main study. [Model implementation](../../src/ptbxl_forecast/models/gated_baseline.py) · [Patient error analysis](../../reports/phase14_patient_errors/REPORT.md)

## How to use this guide

1. Follow one ECG through the [execution pipeline](EXECUTION_PIPELINE.md).
2. Open the files in [study order](STUDY_ORDER.md). Each stop gives you a question you should be able to answer aloud.
3. Pick a slide you expect to defend and find its evidence in [results traceability](RESULTS_TRACEABILITY.md).
4. Use the [experiment registry](EXPERIMENT_REGISTRY.md) for settings, the [repository map](REPOSITORY_MAP.md) for folders, and the [active file list](ACTIVE_FILES.md) for individual scripts.

You can do this entirely by reading. The main study's test tables and record scores are saved here, while its frozen weight files are recorded in a manifest and absent locally. The ECG 553 checkpoints and their validation predictions are present. The [traceability guide](RESULTS_TRACEABILITY.md) covers both the 34-slide deck and the 35-slide update.
