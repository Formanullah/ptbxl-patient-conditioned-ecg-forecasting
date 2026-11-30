# Full-data 7 s → 2.9 s run: `sn4`-gated CNN-LSTM at 100 Hz and 50 Hz

Development-only experiment (2026-11-29). Fold 10 was **not** used; all scores are on
fold 9. These runs did not train on fold 9, but it was used in earlier study development.

## Protocol

| Item | Setting |
|---|---|
| Task | 700 history samples (7 s) → 290 forecast samples (2.9 s), 12 leads, raw mV |
| Model | `sigmoid(gate(h)) * sn4 + correction(h)` CNN-LSTM; width 64, hidden 128, 2 layers, L1 |
| Rates | 100 Hz (original grid) and 50 Hz (anti-aliased history/target; forecast upsampled to 100 Hz before scoring) |
| Training data | All cleaned records of folds 1-8 minus a 20% internal patient holdout: 13,904 records / 12,006 patients |
| Early stopping | Holdout: 3,488 records / 3,001 patients; up to 100 epochs, patience 5, AdamW lr 1e-3, batch 64 |
| Seeds | 42, 123, 999, 7, 2024, 31337 (the study's six seeds); forecast = mean of the six |
| Evaluation | All of fold 9: 2,179 records / 1,938 patients; patient-macro metrics on the 100 Hz grid |

Reproduce, using 12 parallel jobs (about 50 min on 36 CPU cores), then plot:

```sh
uv run --locked python research/long_horizon_pilot.py --model gated --history 700 --horizon 290 \
  --rates 100 50 --hidden 128 --seeds 42 123 999 7 2024 31337 \
  --train-patients 0 --holdout-patients 0 --eval-patients 0 --epochs 100 --patience 5 \
  --jobs 12 --threads 3 --save-checkpoints --save-predictions --output results/full_7s_2p9s.json
uv run --locked python research/plot_forecasts.py results/full_7s_2p9s.predictions.npz \
  --out reports/full_7s_2p9s/figures
```

Best epochs were 42-54 (100 Hz, 43-51 min per model) and 44-53 (50 Hz, 35-41 min per model);
no run reached the 100-epoch cap.

## Results (fold 9, patient-macro, six-seed ensemble)

| Forecast | MAE (mV) | DTW-MAE (mV) | Template MAE (mV) | Beat timing (ms) |
|---|---:|---:|---:|---:|
| Flat (history median) | 0.1156 | 0.1156 | 0.1046 | 298.4 |
| `sn4` | 0.1220 | 0.0799 | **0.0642** | **89.1** |
| Gated CNN-LSTM, 100 Hz | **0.0859** | **0.0686** | 0.0883 | 109.5 |
| Gated CNN-LSTM, 50 Hz | 0.0866 | 0.0691 | 0.0876 | 104.5 |

Paired differences with patient-cluster bootstrap 95% CIs (2,000 resamples over the
ensemble forecasts; this does not include seed-to-seed variability):

| Comparison | ΔMAE (mV) | ΔTemplate MAE (mV) | ΔTiming (ms) |
|---|---|---|---|
| 50 Hz − 100 Hz | +0.0007 [+0.0004, +0.0009] | −0.0006 [−0.0016, +0.0003] | −4.9 [−6.6, −3.2] |
| 100 Hz − `sn4` | −0.0361 [−0.0378, −0.0343] | +0.0240 [+0.0220, +0.0259] | +20.3 [+18.1, +22.7] |
| 50 Hz − `sn4` | −0.0354 [−0.0372, −0.0337] | +0.0234 [+0.0212, +0.0253] | +15.4 [+13.4, +17.4] |

## Figures

All 12 leads are plotted for three representative records, chosen at the 10th, 50th and
90th percentile of the 100 Hz model's record MAE. Each panel shows the last 3 s of history,
the true future, `sn4`, and both CNN-LSTM forecasts.

- [Best decile, ECG 19978](figures/leads12_q10_ecg19978.png)
- [Median, ECG 5139](figures/leads12_q50_ecg5139.png)
- [Worst decile, ECG 15125](figures/leads12_q90_ecg15125.png)
- [MAE by lead](figures/mae_by_lead.png)
- [MAE across the 2.9 s horizon](figures/mae_over_horizon.png)

Any other record can be plotted with `--ecg-ids <id> ...`.

## Interpretation

- **MAE:** both CNN-LSTMs beat `sn4` and the flat forecast clearly, on every lead and at
  every point of the horizon. Error grows from about 0.06 to 0.10 mV over 2.9 s.
- **Morphology and timing:** `sn4` is still clearly better. The plots show why: the
  CNN-LSTM forecasts are smooth. They track baseline drift and the slowly varying signal
  level well, but mostly omit QRS spikes and T waves, especially after the first beat. Under L1, a smooth curve
  scores well when exact beat timing is uncertain.
- **100 Hz vs 50 Hz:** almost identical. 100 Hz has slightly lower MAE (0.7 µV, statistically
  detectable but practically negligible); 50 Hz has slightly better beat timing and trains
  about 20% faster. Neither is a clear winner; 100 Hz is the safer default because it keeps
  content above 25 Hz.
- **Comparison with the original study:** the original Phase 16 model used the same
  architecture but also trained on fold 9 and was tested once on fold 10
  (MAE 0.0850, template 0.0902, timing 110 ms). These fold-9 numbers are of the same
  magnitude, but are from a different fold and training set, so they are not a direct
  replacement for the fold-10 result.

## Limitations

- Fold 9 is a development fold; it was used to screen settings in earlier phases. A new
  independent test set is needed for a final claim.
- The bootstrap intervals treat the six-seed ensemble as fixed.
- Checkpoints and the 126 MB predictions file are in the Git-ignored `results/` folder.
