# Presenter guide: this week's ECG forecasting improvements

The deck has 21 slides. Allow about 20–25 minutes plus questions; for a 10–15 minute overview use slides **1, 2, 3, 4, 5, 6, 9, 10, 12, 13, 15, 18, 19, 21**. Use [REPORT.pdf](REPORT.pdf) for full numbers and settings.

## Before presenting

1. Open [PRESENTATION.pptx](PRESENTATION.pptx) in PowerPoint. Open **View → Notes** to read each slide's script; use **Slide Show → Presenter View** to see it privately while presenting. The [slide PDF](SLIDES.pdf) has the same slide content but no notes.
2. Explain the task and units first. MAE is voltage error in mV, not a percentage accuracy.
3. Say clearly that all numbers come from development fold 9, not an independent test.
4. On ECG figures, explain grey history, black true future, dashed forecast, the 7 s boundary and independent vertical scales. Point out mistakes, not only favorable examples.
5. End with the absence of a fresh independent test and the lack of clinical validation.

## Slide-by-slide speaking notes

### 1. Improving 12-lead ECG forecasts (1 min)

**Say:** This talk covers only this week's work: a longer-horizon pilot, full-data training for the 7-second to 2.9-second task at 100 and 50 hertz, new models that keep beat shape, a blended forecast, and a timing-warp trial that did not help. The blend meets the 0.0988 millivolt MAE target on development data, with better beat shape, but it is not an independent test.

**Point to:** Set the scope: this week's experiments only, not the whole study.

**Transition:** First, the forecasting window and the metrics.

**Evidence:** This week's follow-up reports, 29–30 November 2026.

### 2. What do we forecast? (1 min)

**Say:** On the main task we observe the first 7 seconds of a 12-lead record and forecast the next 2.9 seconds. At 100 Hz this is 700 input samples and 290 future samples per lead. The original 100 Hz records have an end conversion artefact, so the final 0.1 seconds are trimmed. The longer-horizon pilot instead uses six seconds of history and predicts 3.9 seconds.

**Point to:** Point to the blue history, green forecast and small orange trimmed segment.

**Transition:** The different windows lead to different tasks, so their scores are not a fair head-to-head comparison.

**Evidence:** Sources: Phases 0 and 3; LONG_HORIZON_PILOT.md.

### 3. Why a lower MAE can hide a weakness (1 min)

**Say:** A sharp predicted beat that is slightly late creates two errors: the actual beat was missed, and an extra spike was predicted at the wrong time. A smooth line can avoid those errors and get a better pointwise score, even though its waveform is not faithful. This is why the study separates voltage error, timing-tolerant error, beat morphology and beat timing.

**Point to:** Use an imagined true spike and a shifted predicted spike to explain double penalization.

**Transition:** Now we can define the four measurements.

**Evidence:** Sources: Phases 0 and 6.

### 4. Four ways to evaluate a forecast (1 min)

**Say:** All four metrics are lower when the respective error is smaller. MAE measures voltage error point by point. DTW-MAE allows a constrained plus-or-minus 100 millisecond alignment. Template MAE compares representative beat shapes, while beat timing measures capped symmetric distances between predicted and true R-peaks. Patient-macro scoring gives each patient equal weight.

**Point to:** Read the metric names, and distinguish alignment tolerance from explicit beat timing.

**Transition:** These measures were fixed before the subsequent model comparisons.

**Evidence:** Source: Phase 6 evaluation report.

### 5. The causal sn4-gated CNN-LSTM (1 min)

**Say:** The observed history follows two paths. One computes the causal sn4 repeated-cycle forecast. The other creates causal baseline and residual channels, then applies convolutions and a two-layer LSTM. The hidden representation predicts a gate and a correction. The output is sigmoid gate times sn4 plus the correction; no true future information enters either path.

**Point to:** Trace both arrows from the 7-second history into the final forecast.

**Transition:** We compare this model with alternatives trained under different objectives.

**Evidence:** Sources: Phases 10 and 16; gated_baseline.py.

### 6. Exploratory 6 s → 3.9 s pilot (1 min)

**Say:** To lengthen the forecast within a 9.9-second usable recording, the team shortened history to six seconds. The pilot compared 100 and 50 Hz, hidden sizes and increasing data and epoch budgets. All rows used the same 300 fold-9 patients, with two seeds. The largest 50 Hz run had MAE approximately 0.0988158 mV, slightly above 0.0988 even though it rounds to 0.0988.

**Point to:** Point to the exact threshold caveat rather than only the rounded table value.

**Transition:** More training improved pointwise error, but did not improve every metric.

**Evidence:** Source: LONG_HORIZON_PILOT.md; 300 fold-9 patients, two seeds.

### 7. Pilot findings and fair comparison (1 min)

**Say:** As training size and epoch budget increased in this exploratory pilot, pointwise MAE fell while template error increased. The largest-run 50 Hz value was only slightly lower than the 100 Hz value, with two seeds on one development subset; it does not establish a general sampling-rate winner. Different task windows, patients and budgets prevent directly ranking the pilot against the 7-second to 2.9-second full-data experiment.

**Point to:** Explain that fewer observed seconds and a longer prediction are a different forecasting task.

**Transition:** The user chose the main 7-second history for the full training follow-up.

**Evidence:** Source: LONG_HORIZON_PILOT.md.

### 8. Training the 7 s → 2.9 s models (1 min)

**Say:** On 29 November 2026, the full-data experiment trained gated CNN-LSTMs on folds 1–8 after reserving a 20% patient holdout. There were 13,904 training records, 3,488 holdout records and 2,179 fold-9 evaluation records. Models used hidden 128, two LSTM layers, L1 loss, AdamW at 0.001, batch 64, at most 100 epochs and patience 5. Each setting averaged six seeds.

**Point to:** Distinguish the internal holdout from fold 9.

**Transition:** We then compare two sampling rates on the same evaluation grid.

**Evidence:** Source: full_7s_2p9s/REPORT.md.

### 9. 100 Hz versus 50 Hz (1 min)

**Say:** Both six-seed gated ensembles were evaluated on the 100 Hz grid. The 100 Hz model had lower MAE by about 0.0007 mV; 50 Hz had about 4.9 ms lower timing error in this fixed-ensemble patient bootstrap. History and target were anti-alias filtered separately for the 50 Hz path, and its forecast was upsampled for scoring. Information above 25 Hz is lost.

**Point to:** Point to the mixed result: better MAE at 100 Hz, better timing at 50 Hz.

**Transition:** Both still produced overly smooth beats compared with sn4.

**Evidence:** Source: full_7s_2p9s/REPORT.md; development fold 9.

### 10. See the waveform weakness (1 min)

**Say:** These plots show the same preselected median gated-error example in both columns, for leads II and V2. Grey is the final second of history; black is the true future; the dashed line is the prediction. The original gated output is smooth. The selected blend restores visible oscillations, but many beats are still too small, inverted or mistimed. One example cannot establish average performance.

**Point to:** Point to the red 7-second boundary and then compare the same true spikes across columns.

**Transition:** We tried two changes to the sn4 contribution to explore this weakness.

**Evidence:** Source: saved predictions; ECG 5139, median gated-record-MAE example.

### 11. Minimum gate and no-gate variants (1 min)

**Say:** The shape follow-up was documented on 30 November 2026. The original model multiplies sn4 by a sigmoid gate before adding a correction. The minimum-gate version raises that multiplier to between 0.5 and 1. The additive version removes the gate and adds the correction directly to sn4. All were trained with six seeds and the same main-task split. A minimum skip coefficient does not guarantee minimum final amplitude, because the correction may cancel it.

**Point to:** Read the three equations and explicitly mention the possible cancellation.

**Transition:** The internal holdout was then used to choose a trade-off.

**Evidence:** Source: shape_improvement/REPORT.md.

### 12. How the blend was selected (1 min)

**Say:** The selection searched the component ensembles and a grid of weighted blends using the internal holdout. It chose the lowest template MAE subject to holdout MAE at most 0.0968 mV, leaving a 0.002 mV buffer below the user's 0.0988 target. The winner was 90% of the six-seed additive ensemble plus 10% of the six-seed gated ensemble: 12 trained models in total. Its holdout MAE was 0.09624. The holdout also drove early stopping, and component fold-9 scores were already seen.

**Point to:** Point to the constraint, then the 90/10 weights and the 12-model cost.

**Transition:** The following development-fold chart shows the resulting trade-off.

**Evidence:** Source: shape selection summary and shape_improvement/REPORT.md.

### 13. Development results: a real trade-off (1 min)

**Say:** On development fold 9, the chosen blend had MAE 0.098096 mV, template MAE 0.063231 mV and timing 89.19 ms. The original gated ensemble had lower MAE, 0.085932, but worse template and timing. The minimum-gate model is a more conservative MAE trade-off. The chosen blend is only 0.000704 mV below the requested threshold, so this is not a guaranteed result on new data.

**Point to:** First compare the MAE bars to the dashed target, then compare template and timing.

**Transition:** We will inspect every output lead in three preselected examples.

**Evidence:** Sources: saved shape-selection summary and warp result; fold 9.

### 14. All 12 leads: lower-error example (1 min)

**Say:** This is ECG 19978, selected around the 10th percentile of the original gated model's record-level MAE. The grey history ends at the red dotted line, black is the true future and teal dashed is the chosen blend. Every panel has its own vertical scale. The record was selected by the original model's error, not because the blend was known to improve it.

**Point to:** Show the boundary at seven seconds, then point to the lead labels and compare predicted versus true peaks.

**Transition:** The next example is at the median of the original model's error distribution.

**Evidence:** Source: saved fold-9 predictions; ECG 19978, gated-error q10.

### 15. All 12 leads: median-error example (1 min)

**Say:** This is ECG 5139, the original gated model's median-error example. The chosen blend adds oscillatory structure, but it can miss, invert or mis-time real complexes. In some leads the mismatch is substantial. This figure is qualitative; it is not a measure of how often the model works across patients.

**Point to:** Follow one lead across the 7-second boundary, then point out a mismatched peak.

**Transition:** The final example comes from the high-error end of the original model's distribution.

**Evidence:** Source: saved fold-9 predictions; ECG 5139, gated-error q50.

### 16. All 12 leads: higher-error example (1 min)

**Say:** This is ECG 15125, selected around the 90th percentile of the original gated model's record-level MAE. It is included to avoid showing only favorable records. Compare the black future to the teal dashed prediction lead by lead. The q90 label describes the gated model's record error, not the blend's percentile or a clinical severity ranking.

**Point to:** Emphasize the independent y-axis scales and visible failure cases.

**Transition:** We now return to population-level comparisons and uncertainty.

**Evidence:** Source: saved fold-9 predictions; ECG 15125, gated-error q90.

### 17. What the confidence intervals say (1 min)

**Say:** For the chosen blend minus gated ensemble, the fixed-ensemble patient bootstrap estimated MAE plus 0.01216 mV, template minus 0.02506 mV and timing minus 20.27 ms. Against sn4, template improved by only about 0.00102 mV and the timing interval included zero. These intervals sample patients, not training seeds, and do not correct for the full history of development and selection.

**Point to:** Separate the substantial change versus gated from the small template edge over sn4.

**Transition:** A further attempt to correct timing did not improve the result.

**Evidence:** Source: shape_selection/summary.json; 2,000 patient-cluster resamples.

### 18. A learned timing warp did not help (1 min)

**Say:** A separate six-seed model learned a bounded global time shift up to plus or minus 200 ms and a rate scale up to plus or minus 8%, followed by a learned correction. The timing head started at identity, but the correction network was randomly initialized, not a pretrained additive network. Fold-9 MAE was 0.10552 mV, template 0.06502 mV and timing 89.89 ms. The observations do not prove why it underperformed.

**Point to:** Compare the warp numbers with the chosen blend, and avoid claiming a proven failure cause.

**Transition:** The remaining limitations determine what a responsible next experiment should do.

**Evidence:** Source: shape_improvement/REPORT.md; saved warp result; fold 9.

### 19. What we cannot claim (1 min)

**Say:** The blend has no fresh independent test: fold 9 was used during development and fold 10 was opened for the earlier model. The observed MAE margin below target is only about 0.0007 mV. Patient-only intervals exclude retraining variation. Stronger morphology does not mean correct timing, consistent leads or clinical safety. The 12-model blend also increases inference cost, and 50 Hz loses high-frequency signal content.

**Point to:** Say these limitations explicitly before any conclusion.

**Transition:** Here is a practical and testable plan for what should happen next.

**Evidence:** Sources: follow-up reports and Phase 13 plausibility.

### 20. What to do next (1 min)

**Say:** First freeze the candidate, selection rule and metrics before using a genuinely independent external or prospective patient cohort. Report all four metrics, subgroup performance, lead consistency and uncertainty including retraining. Then test a timing-aware or probabilistic method and evaluate compute cost. The repository README and phase reports contain exact commands; saved checkpoints and predictions are in Git-ignored results.

**Point to:** Start with an independent test, not another round of choosing on fold 9.

**Transition:** I will finish with the three conclusions to remember.

**Evidence:** Sources: all_experiments/README.md and linked phase/follow-up reports.

### 21. Three things to remember (1 min)

**Say:** Three conclusions. First, the full-data gated model had low MAE but smoothed the heartbeats. Second, the 90/10 blend improved beat shape and timing and stayed just under the 0.0988 millivolt target on development fold 9. Third, the margin is tiny and fold 9 is not an independent test, so the next step is a frozen evaluation on new patients.

**Point to:** Pause after each conclusion and invite questions about the data, metrics or trade-off.

**Transition:** Open the Q&A using the presenter guide's suggested answers.

**Evidence:** This week's follow-up reports.

## Questions you may receive

**Is 0.0981 mV an accuracy of 98.1%?** No. It is a mean absolute voltage error. Forecasting is not a classification task, and no accuracy percentage follows from it.

**Did the new model pass an independent test?** No. Its 0.098096 mV is on development fold 9, which was used previously; the internal holdout was also used for early stopping. The earlier fold-10 test assessed a different, frozen model.

**Why is the 3.9 s pilot not a fair comparison with the main task?** It used less observed history, a different horizon, a patient subset, fewer seeds and different training budgets. Its best exact MAE was about 0.0988158 mV, slightly above 0.0988 despite rounding.

**Why not use 50 Hz everywhere?** It can save compute, but it discards signal content above 25 Hz. The comparison showed a small MAE penalty and a timing improvement on the evaluated fixed ensembles; it does not establish that one rate wins on every metric or dataset.

**What is sn4 and is it cheating?** It repeats level-matched recent cycles estimated from the observed history. It is a causal baseline. The oracle, in contrast, uses true future beat times and is only a diagnostic.

**Did waveform shape and timing become perfect?** No. The blend improved those measures relative to the gated ensemble, but it has visible errors and only a small template edge over sn4. Its fold-9 MAE margin below the requested threshold is about 0.0007 mV.

**Why not claim that the minimum gate preserves beats?** It preserves a minimum coefficient in the skip path, but the learned correction can cancel that contribution in the final output.

**What is next?** Freeze the model and selection rule; evaluate on new patients from an independent setting; measure morphology, timing, lead consistency, subgroup performance and uncertainty including retraining.
