# Complete ECG forecasting experiment guide

This package explains **the entire study, Phases 0–19, and the later forecasting
and model-improvement experiments**. It summarizes work already performed; no
additional model training or scoring was done to prepare these documents.

## Start here

| What you need | File |
|---|---|
| Full illustrated report | [REPORT.pdf](REPORT.pdf) |
| Editable LaTeX source | [REPORT.tex](REPORT.tex) |
| Presentation, with speaker notes on every slide | [PRESENTATION.pptx](PRESENTATION.pptx) |
| Slides without notes, for easy viewing | [SLIDES.pdf](SLIDES.pdf) |
| What to say, how to present and questions to expect | [PRESENTER_GUIDE.md](PRESENTER_GUIDE.md) |
| Original phase-by-phase study guide | [STUDY_GUIDE.md](../STUDY_GUIDE.md) |

For a quick overview, read the executive summary in the PDF, then present the
short-talk slides listed in the presenter guide. For the complete evidence,
read the report's phase inventory and follow its links to each phase report.
Open the PowerPoint's **View → Notes** pane to see the speaking script, or use
**Slide Show → Presenter View** while presenting. The PDF slides are rendered
from the same slide content; they do not contain speaker notes.

## The experiment in plain language

1. **Question:** Given a patient's first 7 seconds of 12-lead ECG, forecast the
   next 2.9 seconds. At 100 Hz, that is 700 input and 290 forecast samples per
   lead. The final 100 ms of the original record is trimmed because of a
   conversion artifact.
2. **Data protection:** Use patient-level partitions and history-only inputs.
   The original study developed on folds 1–9, froze the model, then opened fold
   10 once. The later follow-ups trained on folds 1–8 and evaluated on fold 9.
3. **Baselines:** A flat forecast repeats the history median. `sn4` estimates a
   cycle from the history and repeats an average of up to four past cycles.
   An *oracle* also knows the true future beat times; it is a diagnostic only
   and is not a deployable forecast.
4. **Metrics:** Patient-macro MAE measures voltage error in mV. DTW-MAE allows
   limited time alignment; template MAE measures beat shape; timing error
   measures the distance between predicted and true beats in milliseconds.
   All are better when lower. **MAE is not a classification accuracy.**
5. **Original model:** A causal `sn4` skip path and a CNN-LSTM produce
   `sigmoid(gate) × sn4 + correction`. The network also sees a causal
   baseline/residual decomposition of the history.
6. **Weakness and follow-up:** Low pointwise error can reward smooth forecasts
   that miss sharp beats. Minimum-gate and no-gate models preserve more
   structure through the skip path, but sharp, mistimed beats can raise MAE.
   The chosen development forecast blends 90% of a six-seed additive ensemble
   with 10% of a six-seed gated ensemble: **12 models total**.

## What was tried across the whole study

| Phases | Experiments and decisions |
|---|---|
| 0 | Flat and seasonal baselines, timing oracle, feasibility |
| 1–1.5 | Reproducible environment, run provenance, data download and hash verification |
| 2–4 | Patient/lead/device characterization, signal quality, trimming and leakage prevention |
| 6, 5 | Timing-aware metrics first, then filters, scaling, features and augmentation |
| 7–8 | Data efficiency, seed correction, multi-run bootstrap and cross-validation |
| 9 | CNN, LSTM, CNN-LSTM, reduced PatchTST and Transformer under L1 |
| 10–12 | Derivative and spectral objectives, `sn4` gating, hyperparameters and robustness |
| 13–15 | Beat plausibility, limb-lead relationships, patient and signal error analyses |
| 16–17 | Freeze the hidden-128 six-seed model; one-time fold-10 test |
| 18–19 | Gate/skip/input ablations and original study documentation |
| Follow-up | 6 s → 3.9 s pilot; full 7 s → 2.9 s at 100/50 Hz; shape variants; blend; timing warp |

Phase 6 was performed before Phase 5. Phases 12–15 and 18 mainly analyzed a
hidden-256 configuration; their detailed results must not be attributed to the
frozen hidden-128 model. The report lists each phase's question, finding and
link to its evidence.

## Results without mixing the tests

### Original one-time fold-10 test

On 24 November 2026, the frozen six-seed gated CNN-LSTM trained using folds 1–9
was tested once on fold 10. Its
MAE was **0.0850 mV**, template MAE **0.0902 mV**, and timing error **110 ms**.
The `sn4` reference had MAE **0.1239 mV**, template MAE **0.0660 mV**, and
timing error **88 ms**. The gated model beat flat and plain L1 CNN-LSTM under
the original comparison rule, but did not beat `sn4` on morphology or timing.
This test assessed the original model, **not the later blend**.

### Recent 7 s → 2.9 s development comparison

The full-data rate comparison was documented on 29 November 2026, followed by
the shape-improvement experiments on 30 November. All rows below use the
100 Hz evaluation grid, all of fold 9, and patient-macro scores. Lower is
better; errors other than timing are in mV.

| Forecast | MAE | DTW-MAE | Template MAE | Timing |
|---|---:|---:|---:|---:|
| `sn4` | 0.122009 | 0.079885 | 0.064247 | 89.15 ms |
| Original gated, 100 Hz | 0.085932 | 0.068623 | 0.088289 | 109.46 ms |
| Minimum gate 0.5 | 0.089653 | 0.063047 | 0.074335 | 90.46 ms |
| Additive, no gate | 0.100710 | 0.057705 | 0.063529 | 89.20 ms |
| **Chosen 90/10 blend** | **0.098096** | **0.057385** | **0.063231** | **89.19 ms** |
| Learned timing warp | 0.105521 | 0.064320 | 0.065023 | 89.89 ms |

The blend's shape and timing improve relative to the gated ensemble, while MAE
gets worse. It is below the requested 0.0988 mV MAE target by only about
**0.0007 mV** on this development fold. The minimum-gate model is a different
trade-off with a larger MAE margin but worse template error than the blend.
The floor guarantees a minimum coefficient on the `sn4` skip path, **not**
the final beat amplitude: the correction could cancel the skip contribution.

The holdout rule selected the smallest template MAE with holdout MAE at most
0.0968 mV. The holdout also drove early stopping, and the component models'
fold-9 results had already been printed. Fold 9 was used in earlier development,
so this is **not a blinded or independent test**. Recent patient-bootstrap
intervals keep the ensemble forecasts fixed; they do not include
retraining-seed variation. Fold 10 is already used and is not a fresh test for
the blend. No result establishes clinical suitability.

### Other follow-ups

- **100 vs 50 Hz:** gated fold-9 MAE was 0.085932 vs 0.086588 mV, while timing
  was 109.46 vs 104.53 ms. The 50 Hz path anti-aliases history and target
  separately and upsamples forecasts for 100 Hz evaluation, but loses content
  above 25 Hz. See the [full-data report](../full_7s_2p9s/REPORT.md).
- **Longer horizon:** the exploratory pilot used 6 s of history and forecast
  3.9 s, with two seeds and 300 fold-9 patients. Its best exact MAE was about
  0.0988158 mV, slightly **above** 0.0988 even though it rounds to 0.0988.
  Different histories, horizons, patients and budgets prevent a fair direct
  comparison with the full-data 7 s → 2.9 s experiment. See the
  [pilot report](../LONG_HORIZON_PILOT.md).
- **Learned timing warp:** bounded shift and scale adjustments did not improve
  the development result. Timing parameters started at identity, while the
  correction network was randomly initialized; the cause of the negative
  result was not established. See the
  [shape-improvement report](../shape_improvement/REPORT.md).

## Clear figures

These are drawn from previously saved forecasts and aggregate scores. On the ECG
plots, grey is the last second of observed history, black is the true future,
teal dashed is the chosen forecast, and the red dotted line is the boundary at
7 seconds. Every lead panel has its own vertical scale.

- [Task windows](figures/task_windows.png) and
  [model and causal skip path](figures/model_overview.png)
- [Development metric trade-offs](figures/metric_comparison.png)
- [Original gated vs blend, two enlarged leads](figures/two_lead_comparison.png)
- All 12 outputs: [lower gated-error example](figures/all_leads_q10.png),
  [median gated-error example](figures/all_leads_q50.png),
  [higher gated-error example](figures/all_leads_q90.png)
- Additional original comparisons:
  [100/50 Hz by lead](../full_7s_2p9s/figures/mae_by_lead.png),
  [100/50 Hz across the horizon](../full_7s_2p9s/figures/mae_over_horizon.png),
  [shape variants by lead](../shape_improvement/figures/mae_by_lead.png), and
  [shape variants across the horizon](../shape_improvement/figures/mae_over_horizon.png).

Examples were selected at the 10th, 50th and 90th percentiles of the original
gated model's record MAE, not by improvement of the blend. The median example
shows substantial remaining mistakes; individual pictures do not establish
population-level performance.

## Reproduce or rebuild

1. Follow the [repository setup](../../README.md#setup-windows-linux-macos-no-admin-rights-needed)
   and the [walkthrough notebook](../../notebooks/ptbxl_experiment_walkthrough.ipynb).
2. For the training commands and settings, see the
   [pilot](../LONG_HORIZON_PILOT.md), [full-data](../full_7s_2p9s/REPORT.md)
   and [shape-improvement](../shape_improvement/REPORT.md) reports. Full
   six-seed training is computationally expensive; adjust parallelism to your
   machine. Avoid overwriting saved results if you need to preserve them.
3. Checkpoints, predictions and numeric JSONs are in Git-ignored `results/`.
   They are needed to regenerate the figures; the included figure PNGs are
   sufficient to rebuild the report and slides. Regenerating the figure PNGs
   reads saved predictions and aggregate scores; it does not train or score
   a model.

From the repository root, with the locked project environment and saved results:

```sh
uv run --locked python reports/all_experiments/build_figures.py
uv run --locked python reports/all_experiments/build_presentation.py
cd reports/all_experiments
pdflatex -interaction=nonstopmode -halt-on-error REPORT.tex
pdflatex -interaction=nonstopmode -halt-on-error REPORT.tex
```

The slide PDF is rendered directly from the same slide specifications as the
PowerPoint, not converted from it. The PowerPoint contains editable text and
shapes, embedded images and actual speaker notes. The original fold-10 test was
one-time; do not rerun it or treat it as a fresh assessment.
