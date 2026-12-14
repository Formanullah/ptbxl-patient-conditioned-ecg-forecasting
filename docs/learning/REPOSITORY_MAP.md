# Repository map

Start in `research/` for the experiment question, `src/ptbxl_forecast/` for the implementation, and `reports/phase*/` for the answer. The separate ECG-only study stores its implementation alongside its results.

```text
.
├── PTB-XL/                         raw data, metadata and checksums
│   ├── ptbxl_database.csv, scp_statements.csv
│   ├── records100/                  model inputs (.hea headers and .dat signals)
│   └── records500/                  higher-rate reference for the edge-artifact study
├── scripts/                        Python downloader and shell/PowerShell entry points
├── configs/base.yaml               settings for the current package
├── pyproject.toml, uv.lock          package, dependencies and locked environment
├── src/ptbxl_forecast/              shared data, models, training and scoring
├── research/                       phase drivers and early benchmark scripts
├── reports/
│   ├── phase0_feasibility/ … phase18_ablations/   main study evidence
│   ├── FINAL_REPORT.md, DECISION_LOG.md, STUDY_GUIDE.md
│   ├── presentation/                slide sources, figures, PowerPoints and PDF renders
│   └── explainability/              ECG 553 and fold-9 damping analyses
├── results/cnn_lstm_fusion_tft_7s3s/
│   ├── source/467dae752d5b534e/     saved code for the ECG-only runs
│   ├── medium/                     selected weights, run settings, predictions and maps
│   └── pilot/                      earlier 2-epoch comparison
├── data/study_v3/                  prepared train/validation arrays for those two cohorts
├── .cache/                        local test and build caches
├── audit/                          later verification scripts, outputs and written findings
├── tests/, .github/workflows/       software checks and CI
├── notebooks/                      experiment walkthrough
├── archive/                        earlier implementations, notebooks, results and decks
└── docs/learning/                  this reading guide
```

## Which files can I skip on a first reading?

| Kind | Paths | Why they are here |
|---|---|---|
| Historical snapshots | [legacy_2ad3e68](../../archive/legacy_2ad3e68/README_ARCHIVE.md), [week5_4e9310a](../../archive/week5_4e9310a/README_ARCHIVE.md), `archive/previous_notebooks/` | Older pipelines, configs, assignment presentations and outputs. A YAML called “final” inside an archive describes that generation. |
| Pilot and replication evidence | `results/.../pilot/`, `reports/explainability/pilot/`, `reports/phase{5,7}_*/unseeded_replicate/` | The pilots use a short budget. Replicate tables document sensitivity to training randomness. Some pilot results are used for historical comparison. The loose `reports/explainability/ecg553_occlusion.png` is byte-identical to the pilot image. |
| Superseded selection | [hidden-256 manifest](../../reports/phase16_final/MANIFEST_superseded_hidden256.json) | Historical final candidate. Its development analyses still appear in the deck. |
| Generated evidence worth keeping | Phase CSVs, JSON, Parquet, plots, `UNSEALED.lock`, slides, per-run `.pt`, `.npz`, `.npy` and cohort manifests | Tables and receipts are how you defend a result. The test lock is an evaluation safeguard. The whole `results/` directory cannot be dismissed as temporary. |
| Prepared inputs | `data/study_v3/854c862bdc7db347/` and `dd368375948bcb74/` under the same parent | Pilot has 42 training and 13 validation records. Medium has 1,731 and 2,183. Each folder contains a manifest, metadata, waves and a scaler. |
| Environment and temporary files | `.venv/`, `.cache/{pytest,ruff,matplotlib,test-temp,explainability-tex}/`, `__pycache__/`, `.DS_Store`, `.vscode/`, `.python-version`, Git metadata | Runtime, test, build and editor support. Current top-level `tools/` and `src/models/` contain bytecode remnants. The main model sources are under `src/ptbxl_forecast/models/`. The expected main-study run cache, `.cache/data/`, is absent. |
| Supporting material | `notebooks/ptbxl_experiment_walkthrough.ipynb`, `audit/01*…06*`, `PTB-XL/example_physionet.py` | Walkthrough, retrospective checks and a dataset-supplied example. These sit outside the frozen training path. |
| Local report exports and scratch builds | [PTB-XL/output/pdf/ecg_forecasting_report](../../PTB-XL/output/pdf/ecg_forecasting_report/README.md) and `PTB-XL/tmp/pdfs/ecg_report/` | The report package documents an earlier assignment pilot at revision `5d7348e`. It includes the source TeX, copied configs, figures and evidence CSVs. The temporary area contains report preparation scripts, compile logs and rendered pages. |

## What remains unverified

- The exact use of loose bytecode, editor files and test scratch data is unverified. The local assignment report documents the source of its tables but says its original checkpoints and prediction arrays are absent. [Report readme](../../PTB-XL/output/pdf/ecg_forecasting_report/README.md)
- There is no evidence in the selected run records that optional model and feature branches in the local source snapshot fed the final tables. Some of those files are still imported or hash-listed. See [active files](ACTIVE_FILES.md).
- The archive documents mention older expanded-cohort claims whose original artifacts are unavailable. The [legacy archive readme](../../archive/legacy_2ad3e68/README_ARCHIVE.md) lists this gap. The archived results use their own protocols.
- The main-study weight and prediction cache is missing. The evidence that remains, and the limits on tracing individual slides back to those original runs, are listed in [results traceability](RESULTS_TRACEABILITY.md).
- The file inventory cannot establish the history of unrecorded runs or which deck was presented. Phase 19 is the written synthesis in [FINAL_REPORT.md](../../reports/FINAL_REPORT.md). The current drivers have no Phase 19 training entry point.
