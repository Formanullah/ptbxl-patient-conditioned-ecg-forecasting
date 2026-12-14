# Group B PTB-XL ECG forecasting

Observe the first **7 seconds** of a 12-lead ECG and forecast the next **2.9 seconds**
(PTB-XL v1.0.3, 100 Hz). The last 0.1 s of every record is a conversion artefact and is
removed.

Run each pipeline step from the repository root.

## Project layout

    group_b_ptb_excel_ecg_his_project/
    ├── .github/workflows/ci.yml
    ├── src/
    │   ├── ecg_loader.py       # PTB-XL reading, quality rules and saved splits
    │   ├── preprocessing.py   # history and target windows, plus the sn4 baseline
    │   ├── forecaster.py       # checkpoint loading, seed averages and the 90/10 blend
    │   ├── models/            # CNN-LSTM, gated, additive and Transformer
    │   ├── train.py
    │   ├── evaluate.py
    │   ├── visualize.py
    │   └── ...
    ├── tests/
    ├── notebooks/             # full/custom experiment and weekly blend walkthrough
    ├── configs/base.yaml
    ├── data/                  # raw/PTB-XL and preprocessed/<split>
    ├── experiments/           # checkpoints and learning curves
    ├── outputs/               # metrics and 12-lead plots
    ├── reports/
    ├── pyproject.toml
    └── requirements.txt

Git ignores the data, experiments and outputs directories. The existing
`python src/<step>.py` commands still launch the same steps.

The weekly blend walkthrough documents the original research run. Its research
scripts and original model architecture are on `features_branch`. The current
training and evaluation commands below use the simplified pipeline in this checkout.

## Setup

Python 3.11 or newer. From the project folder:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch
python -m pip install -e .
python -m src.download_ptbxl                                      # about 550 MB
```

## Run in a notebook

Open [run_small_experiment.ipynb](notebooks/run_small_experiment.ipynb) with the project's
`.venv` Python kernel. Set `DATA_MODE = "full"` to use all eligible patients with
`configs/base.yaml`, or choose `"custom"` for the limits in `configs/small.yaml` and
your own overrides. Run one cell at a time to prepare the data, train each model, compare the
forecasts, plot all 12 leads on the same ECGs for each forecast, and check memorization.
The optional final step scores fold 10.
Each run saves prepared data, checkpoints and outputs under its own run name.

## Run step by step

### 1. Prepare the data

```sh
python -m src.preprocessing
```

Preparation reads `data/raw/PTB-XL`, removes records with dropout, clipping or
inconsistent limb leads, and computes `sn4` from the observed history. It writes
`history.npy`, `target.npy`, `sn4.npy` and `meta.csv` under
`data/preprocessed/train` (folds 1–8) and `data/preprocessed/val` (fold 9).
Patients stay within their assigned split.

An existing root-level `PTB-XL/` download is detected automatically when the new
raw path is absent. Previously prepared `data/train` and `data/val` can still be
read before the first preparation under `data/preprocessed/`. You can also set
`data.root` and `data.prepared_dir` explicitly in the configuration.

### 2. Train

```sh
python -m src.train --model cnn_lstm
python -m src.train --model transformer
python -m src.train --model gated
python -m src.train --model additive
```

Each run trains on the train split and stops early when the validation error stops
improving. Results go to `experiments/<model>/seed42/`: `model.pt`, `history.csv` and
`learning_curve.png`. Expect roughly 30–60 minutes per model on a CPU.

Train more seeds for a more reliable result; evaluation averages all seeds of a model:

```sh
python -m src.train --model gated --seed 123
```

### 3. Evaluate

```sh
python -m src.evaluate --model sn4        # baselines need no training
python -m src.evaluate --model flat
python -m src.evaluate --model cnn_lstm
python -m src.evaluate --model transformer
python -m src.evaluate --model gated
python -m src.evaluate --model additive
python -m src.evaluate --model blend      # latest model
```

Each prints its scores and the table of every model scored so far
(`outputs/val/comparison.csv`). Add `--no-dtw` to skip the slowest metric.

### 4. Plot forecasts

```sh
python -m src.visualize --model blend --with-sn4
python -m src.visualize --model gated --ecg-ids 5139
```

Without `--ecg-ids`, it plots a good, a typical and a poor record (10th, 50th and 90th
percentile of the model's error). Figures go to `outputs/val/<model>/`.

### 5. Check memorization

```sh
python -m src.memorization --model gated
```

See [Is the model memorizing?](#is-the-model-memorizing) below.

### 6. Final test (once, at the very end)

Fold 10 is held back. Use it only after all choices are fixed:

```sh
python -m src.preprocessing --include-test
python -m src.evaluate --model blend --split test --allow-test
```

### Quick first run

To try the whole workflow in minutes, set `max_patients` to e.g. `train: 1000` and
`val: 300` and `epochs` to `5` in `configs/base.yaml`, then use
`python -m src.preprocessing --overwrite`. Before the real run, set them back to `null`
and `100`, then use separate prepared, experiment and output paths for the full run.

## The models

| Name | Forecast |
|---|---|
| `flat` | Each lead's median, repeated (baseline) |
| `sn4` | The patient's last 4 heart cycles, averaged and repeated (baseline) |
| `cnn_lstm` | Convolutions + LSTM over the 7 s history; predicts all 2.9 s at once |
| `transformer` | Encoder-decoder Transformer over 100 ms chunks of the history |
| `gated` | CNN-LSTM that corrects sn4: `sigmoid(gate) × sn4 + correction` |
| `additive` | CNN-LSTM that corrects sn4 without a gate: `sn4 + correction` |
| `patchtst_independent` | Shared patch Transformer forecasts each lead independently |
| `tft_temporal` | Temporal Transformer with gated residual networks |
| `blend` | Latest model: `0.9 × additive + 0.1 × gated` (averaged trained models) |

`sn4` uses only the observed history, so feeding it to a model is not a look at the
future. The blend weights are under `blend` in `configs/base.yaml`.

The Week 8 models run through the same training and evaluation commands.

```sh
python -m src.train --model patchtst_independent --config configs/small.yaml
python -m src.train --model tft_temporal --config configs/small.yaml
python -m src.evaluate --model patchtst_independent --config configs/small.yaml
python -m src.evaluate --model tft_temporal --config configs/small.yaml
```

[The original Week 8 notebooks](notebooks/Transformers/) retain their experiment artifacts
and historical configuration. Their code targets the older 7 s to 3 s pipeline on
`origin/main`. The [saved source snapshot](notebooks/Transformers/results/primary_7s3s_v3_h100/source/3c75119e21ae9da6/)
contains the dynamics training code used by those notebooks.

## Metrics

All are lower-is-better and averaged per patient first, so patients with many records
do not dominate.

| Metric | Measures |
|---|---|
| `mae` | Average voltage error (mV). Not an accuracy percentage |
| `dtw_mae` | Voltage error after allowing a ±100 ms time shift (mV) |
| `template_mae` | Difference of the median heartbeat shape (mV) |
| `beat_timing_ms` | Distance between predicted and true heartbeats (ms; 300 = no beats) |

MAE alone favours smooth forecasts: a sharp beat predicted slightly late is penalized
twice (missed beat + wrong beat), so a flat line can score better than a real-looking
beat. Always compare all four.

## Is the model memorizing?

A forecast that looks like earlier beats can mean different things. The memorization
check measures them separately, on validation patients the model never saw:

1. **Overfitting:** training error much lower than validation error. Also visible in
   `learning_curve.png` as a widening gap.
2. **Lookup behaviour:** the model is no better than copying the future of the training
   patient whose history looks most similar.
3. **Copying training ECGs:** forecasts are much closer to stored training futures than
   real futures are. A smooth "average heartbeat" forecast also scores low here.
4. **Repeating the patient's own beats:** the forecast is close to `sn4`. For `gated`,
   `additive` and `blend` this is by design: they start from the patient's own last
   beats. It is not memorization of training data, but it means the model adds little
   beyond repeating the recent rhythm.

Results go to `outputs/val/<model>/memorization.json`, with a short interpretation
printed at the end. Its thresholds are a rough guide, not a statistical test.

## Configuration

All settings are in `configs/base.yaml`; to keep several versions, copy it and pass
`--config <file>` to every command.

- `data.max_patients`: limit patients per split (`null` = all).
- `data.history` / `data.horizon`: window lengths in samples (100 per second; at most
  990 together).
- `training`: epochs, early-stopping patience, batch size, learning rate, threads,
  device (`auto` uses a GPU if available).
- `models.<name>`: model sizes.
- `blend`: weights of the latest model.

After changing `data`, rerun `src/preprocessing.py --overwrite`. After changing a
model, train again (with `--overwrite` or a new `--seed`): evaluation averages every
run in `experiments/<model>/`.

## Development

```sh
pytest -q            # automatic checks, about 15 s, no dataset needed
ruff format .        # format the code
ruff check .         # style and error checks
```

Code style: PEP 8 enforced by `ruff` (line length 100), type hints on functions, a
docstring for every module and public function, one script per step, and settings only
in `configs/base.yaml`.

The full Phase 0–19 study, its reports and presentations are on `features_branch`.
The earlier pipeline and documents remain in the Git history of `main`.
