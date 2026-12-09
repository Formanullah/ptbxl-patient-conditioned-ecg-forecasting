# ECG forecasting on PTB-XL

Observe the first **7 seconds** of a 12-lead ECG and forecast the next **2.9 seconds**
(PTB-XL v1.0.3, 100 Hz). The last 0.1 s of every record is a conversion artefact and is
removed.

Every step is one command you run yourself; nothing runs automatically.

## Project layout

```text
src/
  download_ptbxl.py    download PTB-XL and verify checksums
  preprocessing.py     step 1: build train/val (and test) arrays
  train.py             step 2: train one model with one seed
  evaluate.py          step 3: score a model and update the comparison table
  visualize.py         step 4: plot all 12 leads of forecasts
  memorization.py      step 5: check memorization vs generalization
  config.py            reads configs/training.yaml
  data.py              PTB-XL reading, defect rules, patient splits, prepared arrays
  baselines.py         flat and sn4 forecasts (no training)
  metrics.py           MAE, DTW-MAE, template MAE, beat timing
  predict.py           loads trained runs, averages seeds, builds the blend
  models/              cnn_lstm.py (CNN-LSTM, gated, additive), transformer.py
configs/training.yaml  all settings
tests/                 automatic checks on synthetic data
```

Generated folders (not in Git): `PTB-XL/` (dataset), `data/` (prepared arrays),
`experiments/` (trained models), `outputs/` (scores and figures).

## Setup

Python 3.11 or newer. From the project folder:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch
pip install -r requirements.txt
python src/download_ptbxl.py --root PTB-XL                           # about 550 MB
```

## Run step by step

### 1. Prepare the data

```sh
python src/preprocessing.py
```

Reads PTB-XL, removes defective records (signal dropout, clipping, inconsistent limb
leads) and writes `data/train` (folds 1–8) and `data/val` (fold 9). Patients never appear
in two splits. It also computes `sn4` for each record. About one minute.

### 2. Train

```sh
python src/train.py --model cnn_lstm
python src/train.py --model transformer
python src/train.py --model gated
python src/train.py --model additive
```

Each run trains on the train split and stops early when the validation error stops
improving. Results go to `experiments/<model>/seed42/`: `model.pt`, `history.csv` and
`learning_curve.png`. Expect roughly 30–60 minutes per model on a CPU.

Train more seeds for a more reliable result; evaluation averages all seeds of a model:

```sh
python src/train.py --model gated --seed 123
```

### 3. Evaluate

```sh
python src/evaluate.py --model sn4        # baselines need no training
python src/evaluate.py --model flat
python src/evaluate.py --model cnn_lstm
python src/evaluate.py --model transformer
python src/evaluate.py --model gated
python src/evaluate.py --model additive
python src/evaluate.py --model blend      # latest model
```

Each prints its scores and the table of every model scored so far
(`outputs/val/comparison.csv`). Add `--no-dtw` to skip the slowest metric.

### 4. Plot forecasts

```sh
python src/visualize.py --model blend --with-sn4
python src/visualize.py --model gated --ecg-ids 5139
```

Without `--ecg-ids`, it plots a good, a typical and a poor record (10th, 50th and 90th
percentile of the model's error). Figures go to `outputs/val/<model>/`.

### 5. Check memorization

```sh
python src/memorization.py --model gated
```

See [Is the model memorizing?](#is-the-model-memorizing) below.

### 6. Final test (once, at the very end)

Fold 10 is held back. Use it only after all choices are fixed:

```sh
python src/preprocessing.py --include-test
python src/evaluate.py --model blend --split test --allow-test
```

### Quick first run

To try the whole workflow in minutes, set `max_patients` to e.g. `train: 1000` and
`val: 300` and `epochs` to `5` in `configs/training.yaml`, then use
`python src/preprocessing.py --overwrite`. Before the real run, set them back to `null`
and `100` and delete the `data/`, `experiments/` and `outputs/` folders.

## The models

| Name | Forecast |
|---|---|
| `flat` | Each lead's median, repeated (baseline) |
| `sn4` | The patient's last 4 heart cycles, averaged and repeated (baseline) |
| `cnn_lstm` | Convolutions + LSTM over the 7 s history; predicts all 2.9 s at once |
| `transformer` | Encoder-decoder Transformer over 100 ms chunks of the history |
| `gated` | CNN-LSTM that corrects sn4: `sigmoid(gate) × sn4 + correction` |
| `additive` | CNN-LSTM that corrects sn4 without a gate: `sn4 + correction` |
| `blend` | Latest model: `0.9 × additive + 0.1 × gated` (averaged trained models) |

`sn4` uses only the observed history, so feeding it to a model is not a look at the
future. The blend weights are under `blend` in `configs/training.yaml`.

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

All settings are in `configs/training.yaml`; to keep several versions, copy it and pass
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
in `configs/training.yaml`.

The full Phase 0–19 study, its reports and presentations are on `features_branch`.
The earlier pipeline and documents remain in the Git history of `main`.
