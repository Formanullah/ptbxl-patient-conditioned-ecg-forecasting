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

## Model equations and references

These are the equations for the original seven forecasts, before the Week 8
PatchTST and TFT additions. The publications below describe underlying methods
or related architectures; the exact ECG implementations are documented in this
repository. Let $X\in\mathbb{R}^{N\times L}$ be the observed ECG and
$Y\in\mathbb{R}^{H\times L}$ the future, with $N=700$, $H=290$ and $L=12$ by
default at 100 Hz. Let $B(X)$ be the `sn4` forecast.

### Flat and SN4 baselines

[`flat`](src/baselines.py) repeats the median of each observed lead for every
forecast step: $\widehat Y_{t,\ell}=\operatorname{median}_{0\le i<N}X_{i,\ell}$.
The median minimizes the sum of absolute deviations among constant forecasts on
the observed history. This is not a last-value persistence forecast.

[`sn4`](src/baselines.py) adapts the seasonal-naive method described by
[Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, §5.2](https://otexts.com/fpp3/toolbox.html#sec-simple-methods).
The four-cycle ECG variant is described in the project's
[Phase 0 preregistration](https://github.com/Formanullah/ptbxl-patient-conditioned-ecg-forecasting/blob/0fb3c33/reports/phase0_feasibility/PREREGISTRATION.md).
[Makowski et al. (2021), *NeuroKit2*](https://doi.org/10.3758/s13428-020-01516-y)
is the citation for the ECG cleaning and lead II R-peak detection, not for SN4.

1. Let $D_{i,\ell}$ be the mean-centered first difference of $X$ and
   $n=N-1$. The code computes the following autocorrelation via FFT, then
   divides by $A(0)$ when positive:

   $$
   A(j)=\frac{1}{n-j}\sum_{\ell=1}^{L}\sum_{i=0}^{n-j-1}D_{i,\ell}D_{i+j,\ell}.
   $$

2. The maximizing lag $j^*$ is searched from 25 to $\min(\lfloor n/2\rfloor,200)$
   samples, narrowed to about $[0.75m,1.25m]$ when at least two valid R–R
   intervals give a median $m$. If the neighboring values have negative
   curvature, the lag is refined to the fractional period below; otherwise $P=j^*$.

   $$
   P=j^*+\operatorname{clip}\!\left(\frac{A(j^*-1)-A(j^*+1)}
   {2[A(j^*-1)-2A(j^*)+A(j^*+1)]},-0.5,0.5\right).
   $$

3. For zero-based $t=0,\ldots,H-1$, align up to four previous cycles at the
   same phase. $I_X$ linearly interpolates the observed samples after clipping
   the index to $[0,N-1]$. Each $m_k$ is the per-lead mean over the corresponding
   observed cycle, with rounded sample boundaries; $m_0$ is the latest cycle's
   mean. The loop stops before the first cycle with any $s_k(t)<0$:

   $$
   s_k(t)=N+t-P\left(\left\lceil\frac{t+1}{P}\right\rceil+k\right),
   \qquad
   B(X)_t=m_0+\frac{1}{K}\sum_{k=0}^{K-1}\big[I_X(s_k(t))-m_k\big].
   $$

   If none can be included, the code wraps a single cycle using
   $I_X(N-P+(t\bmod P))$.

### CNN–LSTM, additive SN4, and gated SN4

[`cnn_lstm`, `additive`, and `gated`](src/models/cnn_lstm.py) share an encoder
design, but are trained separately. The encoder has two 1D convolutions, each
with width 64, kernel size 7, stride 2, padding 3 and a GELU activation.
They reduce $700\rightarrow350\rightarrow175$ time steps. A two-layer LSTM with
hidden size 128 summarizes the sequence. Use
[Hochreiter and Schmidhuber (1997), *Long Short-Term Memory*](https://doi.org/10.1162/neco.1997.9.8.1735)
for LSTM, [Gers et al. (2000), *Learning to Forget*](https://doi.org/10.1162/089976600300015015)
for the forget gate, and [Hendrycks and Gimpel, *Gaussian Error Linear Units*](https://arxiv.org/abs/1606.08415)
for $\operatorname{GELU}(x)=x\Phi(x)$, where $\Phi$ is the standard normal CDF.
[Donahue et al. (CVPR 2015), *Long-term Recurrent Convolutional Networks*](https://arxiv.org/abs/1411.4389)
is a related CNN–LSTM architecture for visual sequences, not the source of these ECG layers.

For each convolution, with input $Z$ zero-padded outside its time range and
kernel $K$, the output at step $u$ and channel $c$ is:

$$
Z'_{u,c}=\operatorname{GELU}\!\left(b_c+
\sum_d\sum_{j=0}^{6}K_{c,d,j}Z_{2u+j-3,d}\right),
$$

where $d$ indexes input channels.

For either LSTM layer, let $a_u$ be its input at encoded step $u$ (the
convolution output for layer 1, the previous layer's hidden state for layer 2).
Writing $v_u=[a_u;h_{u-1}]$, the equations in
[PyTorch's `nn.LSTM` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
can be written with combined input and recurrent weights:

$$
i_u=\sigma(W_i v_u+b_i),\quad f_u=\sigma(W_f v_u+b_f),\quad
o_u=\sigma(W_o v_u+b_o),\quad g_u=\tanh(W_g v_u+b_g),
$$

$$
c_u=f_u\odot c_{u-1}+i_u\odot g_u,\qquad h_u=o_u\odot\tanh(c_u).
$$

Let $h$ be the final hidden output of the top LSTM. The linear heads map it to
$H\times L=3480$ values each, reshaped into a waveform and (when enabled) a gate:

$$
R(h)=\operatorname{reshape}_{H\times L}(W_rh+b_r),\qquad
G(h)=\operatorname{reshape}_{H\times L}\big(\sigma(W_{\text{gate}}h+b_{\text{gate}})\big).
$$

| Model | Forecast | Exact project source |
|---|---|---|
| `cnn_lstm` | $\widehat Y=R(h)$ | [Phase 9 architecture](https://github.com/Formanullah/ptbxl-patient-conditioned-ecg-forecasting/blob/0fb3c33/reports/phase9_models/PREREGISTRATION.md) |
| `additive` | $\widehat Y=B(X)+R(h)$ | [Phase 11 additive ablation](https://github.com/Formanullah/ptbxl-patient-conditioned-ecg-forecasting/commit/c07f5d4) |
| `gated` | $\widehat Y=G(h)\odot B(X)+R(h)$ | [Phase 10 gated architecture](https://github.com/Formanullah/ptbxl-patient-conditioned-ecg-forecasting/blob/0fb3c33/reports/phase10_objectives/PREREGISTRATION.md#objectives) |

The additive model learns what to add to the repeated waveform. The gated model
can also attenuate it independently at each future sample and lead. The gate is
computed from the observed history, not the future or SN4 itself. It scales only
SN4, so the forecast is not a convex average of SN4 and the correction. The
historical studies used different input channels; the current encoder uses the
12 observed leads.

#### Worked example: how the correction and gate are learned

Think of SN4 as a first draft. Suppose it predicts **0.20 mV** for one lead at one
future sample. If the true training value is **0.35 mV**, the additive correction
that would match that example is **+0.15 mV**. The model does not get that number
as a separate target: it takes the 128 numbers in the history summary $h$ and
computes its own correction as a weighted sum plus a bias.

The gated model has a second linear layer with its own weights and biases.
For example, if the gate had just two input features, $[2,1]$, with weights
$[0.7,-0.3]$ and zero bias, its weighted sum would be $2(0.7)+1(-0.3)=1.1$.
Applying sigmoid gives a gate of about **0.75**. The actual layer uses all 128
features and calculates a separate gate for each of the 290 samples and 12 leads.

| Model | Example calculation for a learned correction of +0.10 mV | Forecast |
|---|---|---|
| `additive` (no gate) | Full SN4 + correction: $0.20+0.10$ | 0.30 mV |
| `gated` (gate of 0.75) | Scaled SN4 + correction: $0.75(0.20)+0.10$ | 0.25 mV |

The gate scales SN4, not the correction. A gate near 1 keeps almost all of SN4;
a gate near 0 leaves almost all of the prediction to the correction. The models
are trained separately, so their learned corrections need not be the same.
During training, backpropagation updates the encoder and the heads based on
the **final forecast's error**. There is no separate target for either head.
For the additive model, this is equivalent to learning the residual
$Y-B(X)$ under the same loss. For the gated model, the gate and correction
are learned jointly, and the loss does not require any particular split
between them. At prediction time, neither head sees the future.

### Transformer

[`transformer`](src/models/transformer.py) uses scaled dot-product and multi-head
attention from [Vaswani et al. (2017), *Attention Is All You Need*, Eq. (1)
and §3.2.2](https://arxiv.org/html/1706.03762v7#S3.SS2). For each head:

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}
\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
$$

The ECG architecture is a [Phase 9 adaptation](https://github.com/Formanullah/ptbxl-patient-conditioned-ecg-forecasting/blob/0fb3c33/reports/phase9_models/PREREGISTRATION.md):
flatten each non-overlapping 10-sample block across all 12 leads, project to 128
features, and add its learned position $p_i$. A three-layer encoder reads the 70
history tokens; a two-layer decoder reads 29 learned future queries $q_j$ and
cross-attends to the encoder output. Each attention layer uses eight heads
($d_k=16$); layer normalization is applied before the sublayers, and the
feed-forward blocks use ReLU with inner width 512. Each decoder output $d_j$
is projected back to 120 values:

$$
s_i=W_e\operatorname{vec}(X_{10i:10(i+1)})+b_e+p_i,\qquad
d_{0:29}=\operatorname{Decoder}(q_{0:29},\operatorname{Encoder}(s_{0:70})),\qquad
\widehat Y_{10j:10(j+1)}=\operatorname{reshape}_{10\times12}(W_od_j+b_o).
$$

Unlike the original translation model, this decoder does not consume shifted
true outputs or previous predictions. It runs without a causal decoder mask
and predicts all 29 blocks in parallel from learned queries and observed ECG.
[Carion et al. (2020), DETR](https://arxiv.org/abs/2005.12872) is a related
example of learned decoder queries, not the ECG architecture. This model is
not [PatchTST](https://arxiv.org/abs/2211.14730): its tokens mix leads and
its architecture includes a decoder.

### Training and forecast blend

The shared trainer uses pointwise mean absolute error in [`train.py`](src/train.py),
with [AdamW (Loshchilov and Hutter, ICLR 2019)](https://arxiv.org/abs/1711.05101).
For a batch of $M$ records, the objective is:

$$
\mathcal L=\frac{1}{MHL}\sum_{b=1}^{M}\sum_{t=0}^{H-1}\sum_{\ell=1}^{L}
\left|\widehat Y_{b,t,\ell}-Y_{b,t,\ell}\right|.
$$

[`forecaster.py`](src/forecaster.py) averages the predictions of all available seeds
for each model: $\overline Y_m=\frac{1}{S_m}\sum_{s=1}^{S_m}\widehat Y_{m,s}$.
`blend` does not train a new network. With the default
[configuration](configs/base.yaml), it takes the weighted combination:

$$
\widehat Y_{\mathrm{blend}}=0.9\overline Y_{\mathrm{additive}}+
0.1\overline Y_{\mathrm{gated}}.
$$

[Bates and Granger (1969), *The Combination of Forecasts*](https://doi.org/10.1057/jors.1969.103)
is the general reference. The specific weights are documented in the project's
[weekly improvement report](https://github.com/Formanullah/ptbxl-patient-conditioned-ecg-forecasting/blob/0fb3c33/reports/weekly_improvement/REPORT.tex):
the choice was made during development, not validated on an independent test.

## Metrics

All four [metrics](src/metrics.py) are lower-is-better. Each is computed per ECG
record, then averaged across records within each patient, then across patients.
This stops patients with many records from dominating. Missing scores are
excluded from the average for that metric.

| Metric | What it asks | Unit |
|---|---|---|
| `mae` | How far off are the voltages at the exact same times? | mV |
| `dtw_mae` | How similar are the full waveforms after allowing small timing shifts? | mV |
| `template_mae` | How close are the shape and amplitude of the typical beats? | mV |
| `beat_timing_ms` | How far apart are the detected heartbeat times? | ms |

### Pointwise MAE (`mae`)

Take the absolute difference between prediction and truth for every sample and
lead, then average the differences. With the default forecast this is the mean
of $290\times12$ voltage errors, not an accuracy percentage. A sharp beat that
arrives late can be penalized twice: once where the beat should be and again
where it appears.

### Aligned waveform error (`dtw_mae`)

Dynamic time warping (DTW) compares one lead at a time. It finds an alignment
from the first samples to the last samples that minimizes the sum of absolute
voltage differences. Matches stay in time order, but one sample can match
multiple nearby samples. A matched pair may be no more than **10 samples
(100 ms at 100 Hz)** apart. This allows local timing adjustments, not just
one shift of the whole waveform.

For each lead, divide the minimum total cost by the forecast length (**290**
samples by default), not by the number of matched pairs. Then average the
12 lead scores. This is still a voltage error, not the size of the timing shift.

### Typical heartbeat error (`template_mae`)

For both beat-based metrics, detect R-peaks on **lead II** separately for the
true and predicted futures. The observed history is prepended to each future
for detection, but only peaks in the forecast window are counted.

1. On each side, take a **70-sample window** around each R-peak: 25 samples
   before it and 45 starting at it. Use all 12 leads and discard peaks whose
   windows would extend outside the forecast window.
2. Line up the windows at their R-peaks and take the median at each sample and
   lead to form one typical beat. For each lead, subtract its template voltage
   **8 samples (80 ms)** before the peak to remove the baseline level.
3. Average the absolute difference between the true and predicted templates
   over all $70\times12$ values. The R-peak alignment makes this a measure of
   typical beat shape and amplitude, not when the beats occurred.

If there is a complete true beat but no complete predicted beat, compare the
true template with a flat zero template. If there is no complete true beat,
the metric is undefined (`NaN`) for that record.

### R-peak timing error (`beat_timing_ms`)

Measure the distance from each true R-peak to its nearest predicted R-peak,
then repeat from predicted to true. Cap each distance at **300 ms** and average
within each direction, then average the two directional means. Using both
directions accounts for missed and extra beats, but matches are not one-to-one
and the score is not a count of detection errors.

**Example:** The true peaks are at **500 ms** and **1,300 ms**, and the model
predicts one peak at **550 ms**.

- True to predicted: 50 ms and 750 ms (capped to 300 ms), averaging **175 ms**.
- Predicted to true: the nearest peak is **50 ms** away.
- Final score: $(175+50)/2=$ **112.5 ms**.

If only one side has detected peaks, the score is **300 ms**. If neither side
has detected peaks, it is **0 ms**. That zero means there were no detected peak
times to compare, not that the waveforms match.

**Read the metrics together.** If the predicted beats have the right shape
but arrive 80 ms late, `template_mae` can be low because it aligns the peaks,
and `dtw_mae` can be low because the delay is inside its 100 ms band.
`beat_timing_ms` can still show the delay. Conversely, a flat forecast can
have low pointwise MAE while missing the beat shapes and timing altogether.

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
