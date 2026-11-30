# This week's ECG forecasting improvements

**Scope:** only the experiments run 29–30 November 2026: the 6 s → 3.9 s pilot,
full-data 7 s → 2.9 s training, the 100/50 Hz comparison, shape-preserving
variants, blend selection and the learned timing-warp trial. This is **not** a
summary of the earlier Phase 0–19 study.

| What | File |
|---|---|
| Illustrated weekly report | [REPORT.pdf](REPORT.pdf) |
| Editable LaTeX source | [REPORT.tex](REPORT.tex) |
| Presentation with speaker notes | [PRESENTATION.pptx](PRESENTATION.pptx) |
| Slides without notes | [SLIDES.pdf](SLIDES.pdf) |
| Slide-by-slide presenter guide and Q&A | [PRESENTER_GUIDE.md](PRESENTER_GUIDE.md) |

Open the PowerPoint's **View → Notes** pane to read the talk track, or use
**Slide Show → Presenter View** while presenting.

## What we did this week

1. **Longer horizon (exploratory):** shortened history to 6 s to forecast
   3.9 s. Varied sampling rate, hidden size, training-set size and epochs, with
   two seeds on the same 300 fold-9 patients. More training lowered MAE but
   raised template error. The best exact MAE was 0.0988158 mV, slightly *above*
   0.0988 despite rounding to 0.0988.
2. **Full main task:** trained six-seed gated CNN-LSTM ensembles for
   7 s → 2.9 s on folds 1–8, with a 20% patient holdout for early stopping and
   all of fold 9 for development evaluation.
3. **100 Hz vs 50 Hz:** 100 Hz had slightly lower MAE; 50 Hz had better
   timing and trained about 20% faster, but loses content above 25 Hz.
4. **Shape variants:** the gated model smoothed the beats, so we trained a
   minimum-gate (0.5) and an additive/no-gate model, six seeds each.
5. **Blend:** the internal holdout selected 90% additive + 10% gated
   (12 models in total).
6. **Timing warp:** a bounded learned shift/scale of `sn4` performed worse and
   was not used.

## Results on development fold 9

Patient-macro scores; lower is better. Voltage errors in mV.

| Forecast | MAE | DTW-MAE | Template MAE | Timing |
|---|---:|---:|---:|---:|
| `sn4` (history baseline) | 0.122009 | 0.079885 | 0.064247 | 89.15 ms |
| Gated, 100 Hz | 0.085932 | 0.068623 | 0.088289 | 109.46 ms |
| Gated, 50 Hz | 0.086588 | 0.0691 | 0.08764 | 104.53 ms |
| Minimum gate 0.5 | 0.089653 | 0.063047 | 0.074335 | 90.46 ms |
| Additive, no gate | 0.100710 | 0.057705 | 0.063529 | 89.20 ms |
| **Chosen 90/10 blend** | **0.098096** | **0.057385** | **0.063231** | **89.19 ms** |
| Timing warp | 0.105521 | 0.064320 | 0.065023 | 89.89 ms |

The blend is **0.000704 mV below** the 0.0988 target. Compared with the gated
model it has higher MAE but much better beat shape (template −0.025 mV) and
timing (−20 ms). Its edge over `sn4` in template error is small (≈0.001 mV).

## Figures

- [Forecast windows](figures/task_windows.png) and [model diagram](figures/model_overview.png)
- [Metric trade-offs](figures/metric_comparison.png)
- [Gated vs blend, two enlarged leads](figures/two_lead_comparison.png)
- All 12 leads: [lower-error](figures/all_leads_q10.png),
  [median-error](figures/all_leads_q50.png),
  [higher-error](figures/all_leads_q90.png) examples (selected by the original
  gated model's record MAE; each lead has its own vertical scale)

## How to interpret this

- **Development data, not an independent test.** Fold 9 was used in earlier
  development, component scores were seen before selection, and the holdout
  also drove early stopping.
- **The target margin is small** and may not hold on new patients.
- **MAE is voltage error, not accuracy.** Shape and timing are measured
  separately.
- **No clinical validation.**
- Confidence intervals keep the ensembles fixed and exclude seed variability.

## Rebuild

Training commands and settings are in the
[pilot](../LONG_HORIZON_PILOT.md), [full-data](../full_7s_2p9s/REPORT.md) and
[shape-improvement](../shape_improvement/REPORT.md) reports. From the
repository root:

```sh
uv run --locked python reports/weekly_improvement/build_presentation.py
cd reports/weekly_improvement
pdflatex -interaction=nonstopmode -halt-on-error REPORT.tex
pdflatex -interaction=nonstopmode -halt-on-error REPORT.tex
```
