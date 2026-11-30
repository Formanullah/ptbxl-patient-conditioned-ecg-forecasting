# Longer-horizon CNN-LSTM pilot

This is an exploratory follow-up, not a replacement for the frozen final model.
PTB-XL's 9.9 usable seconds limit this experiment to **6.0 s observed and 3.9 s
forecast**. The original model's 7.0 s → 2.9 s results are on a different task
and cannot be directly compared.

## Method

The `sn4`-gated CNN-LSTM uses the existing 0.67 Hz decomposition, L1 loss,
AdamW, hidden size 128, two layers, learning rate 0.001 and two independent
seeds (42 and 123). Train and early-stopping patients come from folds 1–8;
300 held-out fold-9 patients (334 records) provide the same exploratory
comparison for every run. Fold 10 was not accessed. Scores below are
patient-macro scores of the two-seed ensemble, not statistical significance
tests.

For 50 Hz, history and target are anti-alias filtered and downsampled
separately. Predictions are upsampled to 100 Hz before evaluation against
the original target. The causal `sn4` input is estimated at 100 Hz from
the history only. Downsampling discards signal content above 25 Hz.

## Results

Lower is better; errors other than timing are in mV. Every row uses the
same fold-9 patients.

| Model / setting | Training patients | Maximum epochs | MAE | DTW-MAE | Template MAE | Timing (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Flat | — | — | 0.1149 | 0.1149 | 0.1048 | 300.0 |
| `sn4` | — | — | 0.1257 | 0.0831 | **0.0646** | **103.0** |
| Gated, 100 Hz, hidden 128 | 400 | 3 | 0.1083 | 0.0826 | 0.0771 | 103.0 |
| Gated, 50 Hz, hidden 128 | 400 | 3 | 0.1083 | 0.0830 | 0.0771 | 104.1 |
| Gated, 100 Hz, hidden 64 | 400 | 3 | 0.1090 | 0.0820 | 0.0776 | 103.0 |
| Gated, 50 Hz, hidden 64 | 400 | 3 | 0.1089 | 0.0826 | 0.0800 | 108.3 |
| Gated, 100 Hz, hidden 128 | 1,500 | 10 | 0.1011 | 0.0811 | 0.0862 | 104.4 |
| Gated, 50 Hz, hidden 128 | 1,500 | 10 | 0.1008 | 0.0809 | 0.0857 | 103.4 |
| Gated, 100 Hz, hidden 128 | 2,000 | 20 | 0.0997 | 0.0822 | 0.0887 | 104.0 |
| Gated, 50 Hz, hidden 128 | 2,000 | 20 | **0.0988** | 0.0821 | 0.0889 | 105.8 |

The last row's unrounded MAE is 0.0988158 mV, slightly **above** 0.0988 mV
despite rounding to 0.0988 at four decimal places.

With more data and epochs, MAE improved, but template error increased; this
is a trade-off, not improvement on every metric. The 50 Hz model's MAE was
slightly lower than 100 Hz in the largest run, while morphology and timing
were slightly worse. Two seeds and one selected development fold cannot
establish that 50 Hz is generally better. On this CPU the two training runs
at 2,000 patients took about 177 seconds at 50 Hz versus 227 seconds at
100 Hz, excluding preprocessing and scoring. Different seeds stopped at
different epochs, so this is not a controlled per-epoch speed benchmark.

## Reproduce and next steps

See the [README](../README.md#exploratory-longer-horizon-pilot) for setup and
commands. The specific comparisons were run with:

```sh
uv run --locked python research/long_horizon_pilot.py --output results/pilot.json
uv run --locked python research/long_horizon_pilot.py --train-patients 1500 \
  --holdout-patients 500 --epochs 10 --hidden 128 --output results/scaled.json
uv run --locked python research/long_horizon_pilot.py --train-patients 2000 \
  --holdout-patients 500 --epochs 20 --hidden 128 --output results/extended.json
uv run --locked python research/long_horizon_pilot.py --train-patients 2000 \
  --holdout-patients 500 --epochs 20 --hidden 128 --rates 50 \
  --save-checkpoints --output results/long_horizon_saved_6s_3p9s.json
```

The saved 50 Hz checkpoints were reloaded and their ensemble reproduced the
recorded MAE exactly. JSON results and checkpoints live under `results/`,
which is ignored by Git; the experiment code and this report can be versioned.

Increase training and use more seeds and multi-fold validation before
selecting a configuration. The 100 Hz seed 42 reached the epoch cap in
the largest run, so longer training may still help. Evaluate the selected
model on a genuinely independent dataset: the original fold-10 test has
already been used and is not a fresh test. Do not interpret these results
as evidence of clinical suitability.
