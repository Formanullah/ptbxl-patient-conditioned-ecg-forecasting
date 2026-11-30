# Improving waveform shape and beat timing (7 s → 2.9 s, 100 Hz)

Development-only experiment (2026-11-30). Fold 10 was **not** used.

## The weakness

The full-data `sn4`-gated CNN-LSTM ([full_7s_2p9s](../full_7s_2p9s/REPORT.md)) had good MAE
(0.0859 mV) but smooth forecasts: it scaled the `sn4` beats down with
`sigmoid(gate) * sn4`. Under L1, a damped beat is the safer bet when beat timing is
uncertain. As a result, its template MAE (0.0883 mV) and beat timing (109.5 ms) were worse
than `sn4` alone (0.0642 mV, 89.1 ms). The target was to improve shape and timing while
keeping fold-9 MAE ≤ **0.0988 mV**.

## What was tried

Two variants designed to retain a stronger `sn4` skip-path contribution, trained like the gated model
(all folds 1-8 training patients, internal 20% patient holdout for early stopping,
100 Hz, hidden 128, L1, up to 100 epochs, patience 5, six seeds):

| Variant | Output | Best epochs |
|---|---|---|
| gated (original) | `sigmoid(g) * sn4 + correction` | 42-54 |
| **min-gate 0.5** (`--model floor --gate-floor 0.5`) | `(0.5 + 0.5 sigmoid(g)) * sn4 + correction` | 33-62 |
| **no gate** (`--model additive`) | `sn4 + correction` | 58-71 |

The minimum gate constrains the `sn4` skip coefficient, not the final beat
amplitude: the learned correction can still cancel part of the skip contribution.

Candidates were the three six-seed ensembles, `sn4`, and blends
`w * other + (1 - w) * gated` for `w` = 0.1 … 0.9. The rule was applied
**only on the internal holdout** (3,488 records / 3,001 patients from the
training folds): lowest template MAE among candidates with holdout MAE ≤ 0.0988 − 0.002 mV.

Chosen: **0.9 × no-gate + 0.1 × gated** (holdout MAE 0.0962, template 0.0636, timing 87.5 ms).

## Fold-9 results (2,179 records / 1,938 patients, patient-macro)

| Forecast | MAE | DTW-MAE | Template MAE | Beat timing (ms) |
|---|---:|---:|---:|---:|
| `sn4` | 0.1220 | 0.0799 | 0.0642 | 89.1 |
| gated (original) | **0.0859** | 0.0686 | 0.0883 | 109.5 |
| min-gate 0.5 | 0.0897 | 0.0630 | 0.0743 | 90.5 |
| no gate | 0.1007 | 0.0577 | 0.0635 | 89.2 |
| **chosen: 0.9 no-gate + 0.1 gated** | 0.0981 | **0.0574** | **0.0632** | **89.2** |

The min-gate and no-gate rows were printed by the training script, so they were seen
before selection; the selection itself used only the internal holdout.

Chosen − reference, patient-cluster bootstrap 95% CI (2,000 resamples, ensembles fixed):

| Reference | ΔMAE (mV) | ΔTemplate MAE (mV) | ΔTiming (ms) |
|---|---|---|---|
| gated | +0.0122 [+0.0112, +0.0131] | −0.0251 [−0.0268, −0.0231] | −20.3 [−22.6, −18.0] |
| `sn4` | −0.0239 [−0.0252, −0.0226] | −0.0010 [−0.0014, −0.0006] | +0.0 [−0.4, +0.4] |

## Interpretation

- **The trade-off improves on this development fold.** The chosen forecast has lower
  MAE, DTW-MAE and template MAE than `sn4`, with a timing difference whose interval
  includes zero. Its template advantage over `sn4` is small (0.0010 mV). Compared with
  the gated model, template error falls by 28% and timing error by about 20 ms.
  Important waveform errors remain; this is not a clinical validation.
- **The cost is MAE.** It rises from 0.0859 to 0.0981 mV, which is under the 0.0988
  target but by only 0.0007 mV. Holdout MAE (0.0962) was lower than fold-9 MAE, so the
  margin could disappear on new data.
- **A different trade-off** is the min-gate 0.5 ensemble: six models instead of the
  blend's 12, MAE 0.0897 (well under the target), template 0.0743 and timing 90.5 ms.
  On the holdout, an equal no-gate/gated
  blend sits between the two (MAE 0.0879, template 0.0674, timing 88.8 ms); it was
  not scored on fold 9 to avoid selecting on that fold.
- **Plots:** some chosen forecasts retain more visible waveform structure and follow
  baseline drift, while timing and amplitude mismatches remain. Their error over the
  horizon is higher than the gated model's; a mistimed sharp beat can cost more MAE
  than a smooth curve.

## Follow-up: learned timing correction (negative result)

Mistimed sharp beats are what make the shape-preserving forecasts cost MAE, so a
further variant (`--model warp`, `WarpedBaselineCNNLSTM`) re-times `sn4` before adding
the correction: `forecast(t) = sn4(shift + t * (1 + scale)) + correction`. The network
predicts one `shift` (up to ±20 samples = ±200 ms) and one `scale` (up to ±8% period
change) per record, from the history. Both timing parameters start at zero (identity);
the correction network is randomly initialized, not loaded from a trained no-gate
model. It was trained with the same data, seeds and settings.

| Run (six seeds) | Holdout L1 per seed (mV) | Best epochs | Fold-9 MAE | Template MAE | Timing (ms) |
|---|---|---|---:|---:|---:|
| no gate | 0.1007-0.1012 | 58-71 | 0.1007 | 0.0635 | 89.2 |
| timing-corrected | 0.1037-0.1042 | 13-27 | 0.1055 | 0.0650 | 89.9 |

- **The examined timing changes were small.** On 400 internal-holdout records from
  three seeds, the mean shift was about 0.2 samples (2 ms; largest 1.4 samples) and
  the period change stayed below 1%. This does not establish whether other settings
  could learn a useful correction.
- **The cause of the higher error is not established.** The best checkpoints occurred
  at epochs 13-27, earlier than for the additive runs, but this alone does not explain
  the difference.
- The variant was therefore not added to the selection; the chosen forecast above is
  unchanged. A future study could test different signals or objectives, such as explicit
  beat-time targets, without assuming the cause of this run's result.

Reproduce: use `$COMMON` from the section below with `--model warp --jobs 6 --threads 6
--output results/full_7s_2p9s_warp.json` (about 25 minutes).

## Figures

- [Best decile, ECG 19978](figures/leads12_q10_ecg19978.png)
- [Median, ECG 5139](figures/leads12_q50_ecg5139.png)
- [Worst decile, ECG 15125](figures/leads12_q90_ecg15125.png)
- [MAE by lead](figures/mae_by_lead.png)
- [MAE across the horizon](figures/mae_over_horizon.png)

Records are chosen by the gated model's record MAE, as in the earlier report.

## Reproduce

```sh
COMMON="--history 700 --horizon 290 --rates 100 --hidden 128 --seeds 42 123 999 7 2024 31337 \
  --train-patients 0 --holdout-patients 0 --eval-patients 0 --epochs 100 --patience 5 \
  --jobs 6 --threads 3 --save-checkpoints --save-predictions"
uv run --locked python research/long_horizon_pilot.py --model floor --gate-floor 0.5 $COMMON \
  --output results/full_7s_2p9s_floor05.json
uv run --locked python research/long_horizon_pilot.py --model additive $COMMON \
  --output results/full_7s_2p9s_additive.json
uv run --locked python research/shape_selection.py   # needs the gated run as well
uv run --locked python research/plot_forecasts.py results/shape_selection/predictions.npz \
  --out reports/shape_improvement/figures
```

Each pair of runs takes about 65 minutes on 36 CPU cores. Outputs are in the
Git-ignored `results/` folder.

## Limitations

- Fold 9 is a development fold used in earlier phases; an independent test set is needed
  before claiming this result.
- The holdout used for selection also drove early stopping.
- Bootstrap intervals treat each six-seed ensemble as fixed.
