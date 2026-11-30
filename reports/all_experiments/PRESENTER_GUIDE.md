# Presenter guide: the complete ECG forecasting study

The deck has 34 slides. Allow about 35–45 minutes plus questions; for a 15–20 minute overview use slides **1, 2, 3, 5, 6, 7, 10, 12, 13, 17, 19, 22, 23, 25, 26, 28, 31, 32, 34**. Use the full report when the audience wants every phase and quantitative detail.

## Before presenting

1. Open [PRESENTATION.pptx](PRESENTATION.pptx) in PowerPoint. Open **View → Notes** to read each slide's script; use **Slide Show → Presenter View** to see it privately while presenting. The [slide PDF](SLIDES.pdf) has the same slide content but no notes.
2. Explain the task and units first. MAE is voltage error in mV, not a percentage accuracy.
3. Keep the original one-time fold-10 test separate from the newer fold-9 development blend.
4. On ECG figures, explain grey history, black true future, dashed forecast, the 7 s boundary and independent vertical scales. Point out mistakes, not only favorable examples.
5. End with the absence of a fresh independent test and the lack of clinical validation.

## Slide-by-slide speaking notes

### 1. Patient-conditioned ECG forecasting (1 min)

**Say:** This presentation covers the original PTB-XL study and the later attempts to improve waveform shape. We predict a continuous 12-lead waveform, not a diagnosis. The main message is that a low average voltage error and a realistic beat are different goals. The final development blend meets the requested MAE threshold on fold 9, but it still needs an independent test.

**Point to:** Introduce the two questions: how low is the error, and are the beats actually realistic?

**Transition:** First I will show the observation and forecast windows.

**Evidence:** Sources: original Phase 0–19 reports and recent follow-up reports.

### 2. What do we forecast? (1 min)

**Say:** On the main task we observe the first 7 seconds of a 12-lead record and forecast the next 2.9 seconds. At 100 Hz this is 700 input samples and 290 future samples per lead. The original 100 Hz records have an end conversion artefact, so the final 0.1 seconds are trimmed. The longer-horizon pilot instead uses six seconds of history and predicts 3.9 seconds.

**Point to:** Point to the blue history, green forecast and small orange trimmed segment.

**Transition:** The different windows lead to different tasks, so their scores are not a fair head-to-head comparison.

**Evidence:** Sources: Phases 0 and 3; LONG_HORIZON_PILOT.md.

### 3. The whole experimental sequence (1 min)

**Say:** The study was not a single training run. It started with feasibility, data verification, quality and leakage checks. It fixed metrics and validated a statistical comparison method before screening model families and objectives. It then assessed robustness and physiology, froze a model, opened the test fold once, and ran ablations. The recent work is development follow-up, not a new test.

**Point to:** Follow the rows from data and evaluation to training, testing and follow-up.

**Transition:** We start with how the data was prepared safely.

**Evidence:** Sources: phase reports 0–19 and the follow-up reports.

### 4. Data quality and patient-level splits (1 min)

**Say:** The work used PTB-XL v1.0.3. File hashes were verified; the upstream RECORDS list was not used because it was malformed. Quality checks removed defective development records and the final 100 milliseconds. Splitting by patient prevents records from the same patient appearing in both training and evaluation. Labels and future-dependent filtering are excluded from model inputs.

**Point to:** Point to the patient boundary and the history-only rule.

**Transition:** With the data protected, we can ask what baseline predictions can achieve.

**Evidence:** Sources: Phases 1, 1.5, 2, 3 and 4.

### 5. What are sn4 and the oracle? (1 min)

**Say:** The flat reference repeats the history median. The sn4 reference estimates a cycle length from the past, averages up to four level-matched previous cycles, and repeats them; it is causal. The oracle places historical beat morphology at the true future beat times. It uses future information, so it is only a diagnostic. In Phase 0 the oracle was about 34% below the flat median baseline in MAE, showing how much correct timing could matter.

**Point to:** Contrast causal sn4 with the impossible future-informed oracle.

**Transition:** This leads directly to the evaluation problem.

**Evidence:** Source: Phase 0 feasibility report; original 7 s → 3 s exploration.

### 6. Why a lower MAE can hide a weakness (1 min)

**Say:** A sharp predicted beat that is slightly late creates two errors: the actual beat was missed, and an extra spike was predicted at the wrong time. A smooth line can avoid those errors and get a better pointwise score, even though its waveform is not faithful. This is why the study separates voltage error, timing-tolerant error, beat morphology and beat timing.

**Point to:** Use an imagined true spike and a shifted predicted spike to explain double penalization.

**Transition:** Now we can define the four measurements.

**Evidence:** Sources: Phases 0 and 6.

### 7. Four ways to evaluate a forecast (1 min)

**Say:** All four metrics are lower when the respective error is smaller. MAE measures voltage error point by point. DTW-MAE allows a constrained plus-or-minus 100 millisecond alignment. Template MAE compares representative beat shapes, while beat timing measures capped symmetric distances between predicted and true R-peaks. Patient-macro scoring gives each patient equal weight.

**Point to:** Read the metric names, and distinguish alignment tolerance from explicit beat timing.

**Transition:** These measures were fixed before the subsequent model comparisons.

**Evidence:** Source: Phase 6 evaluation report.

### 8. Preprocessing and training-data size (1 min)

**Say:** The preprocessing study tested filters, scalers, features and augmentation. Most effects were small. A seeded recheck supported using a causal 0.67 Hz baseline and residual as input channels, while retaining the raw-millivolt target. The data-size experiment found diminishing MAE gains and did not fix timing. It also exposed a seeding issue that was corrected before later studies.

**Point to:** Point to the separation between preprocessing inputs and the raw forecast target.

**Transition:** Small improvements require a reliable comparison method.

**Evidence:** Sources: Phase 5 preprocessing and Phase 7 data efficiency.

### 9. How we reduce false wins (1 min)

**Say:** Training randomness can make small differences look convincing. In the study's false-win probe, the old procedure declared wins between identical configurations 41% of the time. The revised comparison used six runs per arm and a bootstrap over runs and patients; the probe fell to 2.8%. Fold 9 screened models and nine-fold cross-validation confirmed selected candidates.

**Point to:** Emphasize that the percentages describe this particular false-win experiment.

**Transition:** We can now compare the model families under the same loss.

**Evidence:** Source: Phase 8 validation report.

### 10. Five model families under L1 loss (1 min)

**Say:** These are six-seed ensemble scores from the same fold-9 screening stage. CNN-LSTM had the lowest pointwise MAE, but its template and timing scores show poor beat fidelity relative to sn4. PatchTST was a reduced CPU configuration; these results do not characterize every possible Transformer or PatchTST. An archived TFT experiment had different settings and is not included as a directly comparable Phase 9 arm.

**Point to:** Compare CNN-LSTM's MAE with its template and timing, then compare sn4.

**Transition:** The shortlist was checked across nine patient-level folds.

**Evidence:** Source: Phase 9; six-seed fold-9 ensembles, errors in mV except timing.

### 11. Cross-validation confirmed the trade-off (1 min)

**Say:** The original study confirmed CNN-LSTM, Transformer and the CNN reference in nine-fold CV, with a three-seed ensemble for each fold. CNN-LSTM's mean MAE was 0.0866 mV versus 0.0940 for CNN and was lower in all nine folds. But its beat-template error was worse. Predicting only the eight independent leads and deriving the rest also increased MAE, so 12 outputs were kept.

**Point to:** Distinguish these CV means from the previous slide's six-seed fold-9 scores.

**Transition:** The next experiment changed the objective and model head rather than only the architecture.

**Evidence:** Source: Phase 9 stages C and D.

### 12. The causal sn4-gated CNN-LSTM (1 min)

**Say:** The observed history follows two paths. One computes the causal sn4 repeated-cycle forecast. The other creates causal baseline and residual channels, then applies convolutions and a two-layer LSTM. The hidden representation predicts a gate and a correction. The output is sigmoid gate times sn4 plus the correction; no true future information enters either path.

**Point to:** Trace both arrows from the 7-second history into the final forecast.

**Transition:** We compare this model with alternatives trained under different objectives.

**Evidence:** Sources: Phases 10 and 16; gated_baseline.py.

### 13. Changing the objective and skip path (1 min)

**Say:** Phase 10 compared plain L1, a derivative penalty, a spectral objective and sn4 gating for CNN-LSTM. The spectral objective helped morphology and timing at an MAE cost versus L1. The gated network improved both MAE and gatekeepers against the plain L1 model across CV, but sn4 alone still had better morphology and timing. The derivative objective did not help.

**Point to:** Read across each row rather than ranking on MAE alone.

**Transition:** The team then tuned the model and checked whether that choice held across folds.

**Evidence:** Source: Phase 10; nine-fold means, three-seed ensembles per fold.

### 14. Why the final hidden size was 128 (1 min)

**Say:** The fold-9 tuning result initially favored hidden size 256, by about 0.00077 mV MAE. Nine-fold confirmation then found worse template error in eight of nine folds and worse timing in all nine, so the final model reverted to 128. Robustness checks also found weaknesses for AF/flutter and a missing lead II. The detailed Phase 12–15 analyses mainly used hidden 256.

**Point to:** Point from the fold-9 improvement to the cross-validation reversal.

**Transition:** The plausible-looking output still needed a physiological check.

**Evidence:** Sources: Phases 11 and 12; decision D12.1.

### 15. What the error analyses found (1 min)

**Say:** In the analyzed hidden-256 configuration, predicted beats were strongly damped, about 28% of reference amplitude, and limb-lead relations failed the study's criterion in 19% of records. AF/flutter, hypertrophy, pacing and baseline wander were associated with difficult cases. Benefits over plain L1 were concentrated in periodic histories, and the gate tracked periodicity. These observations are associations, not clinical diagnoses.

**Point to:** Emphasize amplitude and lead relations as failure modes that MAE alone misses.

**Transition:** Next comes the freeze and the original one-time test.

**Evidence:** Sources: Phases 13, 14 and 15; hidden-256 analyses.

### 16. Freeze before opening the test fold (1 min)

**Say:** Before the original test, the selected hidden-128 architecture, preprocessing and six seed weights were frozen and their hashes recorded. The model was trained using folds 1–9, with patient-level separation from fold 10. Phase 17 opened fold 10 once for the locked analysis. Because that fold is now known, it is not a fresh test for today's shape-preserving blend.

**Point to:** Point to the sequence freeze, hash, then one-time test.

**Transition:** Here are the original test results, kept separate from the later fold-9 results.

**Evidence:** Sources: Phases 16 and 17.

### 17. The frozen model on fold 10 (1 min)

**Say:** On 24 November 2026, the original gated ensemble achieved MAE 0.0850 mV on fold 10. It beat the flat and plain L1 CNN-LSTM references under the original statistical rule, but sn4 remained better on template shape and beat timing. These rows are ensemble scores; the primary run-and-patient bootstrap compares individual runs and does not necessarily equal subtraction of ensemble rows.

**Point to:** Read the final and sn4 rows across all columns, not only the first number.

**Transition:** Ablations explain why the model traded morphology for pointwise performance.

**Evidence:** Source: Phase 17; one-time fold-10 test; mV except timing.

### 18. Which components mattered? (1 min)

**Say:** The fold-9 ablation used hidden 256, not the frozen hidden-128 model. Removing the gate kept sn4-like morphology and timing, but increased MAE by about 0.0161 mV in the run-level comparison. Giving sn4 only as an input rather than a skip path lost most of the timing benefit. Raw input improved MAE on this one fold, but that result was not confirmed in nine-fold CV.

**Point to:** Highlight the gate as a shape-versus-MAE trade-off and the skip path as a timing contribution.

**Transition:** These findings motivated the later shape-preserving experiments.

**Evidence:** Source: Phase 18; six seeds, hidden 256, fold 9.

### 19. Exploratory 6 s → 3.9 s pilot (1 min)

**Say:** To lengthen the forecast within a 9.9-second usable recording, the team shortened history to six seconds. The pilot compared 100 and 50 Hz, hidden sizes and increasing data and epoch budgets. All rows used the same 300 fold-9 patients, with two seeds. The largest 50 Hz run had MAE approximately 0.0988158 mV, slightly above 0.0988 even though it rounds to 0.0988.

**Point to:** Point to the exact threshold caveat rather than only the rounded table value.

**Transition:** More training improved pointwise error, but did not improve every metric.

**Evidence:** Source: LONG_HORIZON_PILOT.md; 300 fold-9 patients, two seeds.

### 20. Pilot findings and fair comparison (1 min)

**Say:** As training size and epoch budget increased in this exploratory pilot, pointwise MAE fell while template error increased. The largest-run 50 Hz value was only slightly lower than the 100 Hz value, with two seeds on one development subset; it does not establish a general sampling-rate winner. Different task windows, patients and budgets prevent directly ranking the pilot against the 7-second to 2.9-second full-data experiment.

**Point to:** Explain that fewer observed seconds and a longer prediction are a different forecasting task.

**Transition:** The user chose the main 7-second history for the full training follow-up.

**Evidence:** Source: LONG_HORIZON_PILOT.md.

### 21. Training the 7 s → 2.9 s models (1 min)

**Say:** On 29 November 2026, the full-data experiment trained gated CNN-LSTMs on folds 1–8 after reserving a 20% patient holdout. There were 13,904 training records, 3,488 holdout records and 2,179 fold-9 evaluation records. Models used hidden 128, two LSTM layers, L1 loss, AdamW at 0.001, batch 64, at most 100 epochs and patience 5. Each setting averaged six seeds.

**Point to:** Distinguish the internal holdout from fold 9.

**Transition:** We then compare two sampling rates on the same evaluation grid.

**Evidence:** Source: full_7s_2p9s/REPORT.md.

### 22. 100 Hz versus 50 Hz (1 min)

**Say:** Both six-seed gated ensembles were evaluated on the 100 Hz grid. The 100 Hz model had lower MAE by about 0.0007 mV; 50 Hz had about 4.9 ms lower timing error in this fixed-ensemble patient bootstrap. History and target were anti-alias filtered separately for the 50 Hz path, and its forecast was upsampled for scoring. Information above 25 Hz is lost.

**Point to:** Point to the mixed result: better MAE at 100 Hz, better timing at 50 Hz.

**Transition:** Both still produced overly smooth beats compared with sn4.

**Evidence:** Source: full_7s_2p9s/REPORT.md; development fold 9.

### 23. See the waveform weakness (1 min)

**Say:** These plots show the same preselected median gated-error example in both columns, for leads II and V2. Grey is the final second of history; black is the true future; the dashed line is the prediction. The original gated output is smooth. The selected blend restores visible oscillations, but many beats are still too small, inverted or mistimed. One example cannot establish average performance.

**Point to:** Point to the red 7-second boundary and then compare the same true spikes across columns.

**Transition:** We tried two changes to the sn4 contribution to explore this weakness.

**Evidence:** Source: saved predictions; ECG 5139, median gated-record-MAE example.

### 24. Minimum gate and no-gate variants (1 min)

**Say:** The shape follow-up was documented on 30 November 2026. The original model multiplies sn4 by a sigmoid gate before adding a correction. The minimum-gate version raises that multiplier to between 0.5 and 1. The additive version removes the gate and adds the correction directly to sn4. All were trained with six seeds and the same main-task split. A minimum skip coefficient does not guarantee minimum final amplitude, because the correction may cancel it.

**Point to:** Read the three equations and explicitly mention the possible cancellation.

**Transition:** The internal holdout was then used to choose a trade-off.

**Evidence:** Source: shape_improvement/REPORT.md.

### 25. How the blend was selected (1 min)

**Say:** The selection searched the component ensembles and a grid of weighted blends using the internal holdout. It chose the lowest template MAE subject to holdout MAE at most 0.0968 mV, leaving a 0.002 mV buffer below the user's 0.0988 target. The winner was 90% of the six-seed additive ensemble plus 10% of the six-seed gated ensemble: 12 trained models in total. Its holdout MAE was 0.09624. The holdout also drove early stopping, and component fold-9 scores were already seen.

**Point to:** Point to the constraint, then the 90/10 weights and the 12-model cost.

**Transition:** The following development-fold chart shows the resulting trade-off.

**Evidence:** Source: shape selection summary and shape_improvement/REPORT.md.

### 26. Development results: a real trade-off (1 min)

**Say:** On development fold 9, the chosen blend had MAE 0.098096 mV, template MAE 0.063231 mV and timing 89.19 ms. The original gated ensemble had lower MAE, 0.085932, but worse template and timing. The minimum-gate model is a more conservative MAE trade-off. The chosen blend is only 0.000704 mV below the requested threshold, so this is not a guaranteed result on new data.

**Point to:** First compare the MAE bars to the dashed target, then compare template and timing.

**Transition:** We will inspect every output lead in three preselected examples.

**Evidence:** Sources: saved shape-selection summary and warp result; fold 9.

### 27. All 12 leads: lower-error example (1 min)

**Say:** This is ECG 19978, selected around the 10th percentile of the original gated model's record-level MAE. The grey history ends at the red dotted line, black is the true future and teal dashed is the chosen blend. Every panel has its own vertical scale. The record was selected by the original model's error, not because the blend was known to improve it.

**Point to:** Show the boundary at seven seconds, then point to the lead labels and compare predicted versus true peaks.

**Transition:** The next example is at the median of the original model's error distribution.

**Evidence:** Source: saved fold-9 predictions; ECG 19978, gated-error q10.

### 28. All 12 leads: median-error example (1 min)

**Say:** This is ECG 5139, the original gated model's median-error example. The chosen blend adds oscillatory structure, but it can miss, invert or mis-time real complexes. In some leads the mismatch is substantial. This figure is qualitative; it is not a measure of how often the model works across patients.

**Point to:** Follow one lead across the 7-second boundary, then point out a mismatched peak.

**Transition:** The final example comes from the high-error end of the original model's distribution.

**Evidence:** Source: saved fold-9 predictions; ECG 5139, gated-error q50.

### 29. All 12 leads: higher-error example (1 min)

**Say:** This is ECG 15125, selected around the 90th percentile of the original gated model's record-level MAE. It is included to avoid showing only favorable records. Compare the black future to the teal dashed prediction lead by lead. The q90 label describes the gated model's record error, not the blend's percentile or a clinical severity ranking.

**Point to:** Emphasize the independent y-axis scales and visible failure cases.

**Transition:** We now return to population-level comparisons and uncertainty.

**Evidence:** Source: saved fold-9 predictions; ECG 15125, gated-error q90.

### 30. What the confidence intervals say (1 min)

**Say:** For the chosen blend minus gated ensemble, the fixed-ensemble patient bootstrap estimated MAE plus 0.01216 mV, template minus 0.02506 mV and timing minus 20.27 ms. Against sn4, template improved by only about 0.00102 mV and the timing interval included zero. These intervals sample patients, not training seeds, and do not correct for the full history of development and selection.

**Point to:** Separate the substantial change versus gated from the small template edge over sn4.

**Transition:** A further attempt to correct timing did not improve the result.

**Evidence:** Source: shape_selection/summary.json; 2,000 patient-cluster resamples.

### 31. A learned timing warp did not help (1 min)

**Say:** A separate six-seed model learned a bounded global time shift up to plus or minus 200 ms and a rate scale up to plus or minus 8%, followed by a learned correction. The timing head started at identity, but the correction network was randomly initialized, not a pretrained additive network. Fold-9 MAE was 0.10552 mV, template 0.06502 mV and timing 89.89 ms. The observations do not prove why it underperformed.

**Point to:** Compare the warp numbers with the chosen blend, and avoid claiming a proven failure cause.

**Transition:** The remaining limitations determine what a responsible next experiment should do.

**Evidence:** Source: shape_improvement/REPORT.md; saved warp result; fold 9.

### 32. What we cannot claim (1 min)

**Say:** The blend has no fresh independent test: fold 9 was used during development and fold 10 was opened for the earlier model. The observed MAE margin below target is only about 0.0007 mV. Patient-only intervals exclude retraining variation. Stronger morphology does not mean correct timing, consistent leads or clinical safety. The 12-model blend also increases inference cost, and 50 Hz loses high-frequency signal content.

**Point to:** Say these limitations explicitly before any conclusion.

**Transition:** Here is a practical and testable plan for what should happen next.

**Evidence:** Sources: follow-up reports and Phase 13 plausibility.

### 33. What to do next (1 min)

**Say:** First freeze the candidate, selection rule and metrics before using a genuinely independent external or prospective patient cohort. Report all four metrics, subgroup performance, lead consistency and uncertainty including retraining. Then test a timing-aware or probabilistic method and evaluate compute cost. The repository README and phase reports contain exact commands; saved checkpoints and predictions are in Git-ignored results.

**Point to:** Start with an independent test, not another round of choosing on fold 9.

**Transition:** I will finish with the three conclusions to remember.

**Evidence:** Sources: all_experiments/README.md and linked phase/follow-up reports.

### 34. Three things to remember (1 min)

**Say:** First, the original model generalized to the one-time fold-10 test for pointwise error, but lost to sn4 on beat shape and timing. Second, the later blend improved the shape and timing trade-off on development fold 9 while just meeting the requested MAE threshold. Third, that improvement is not a clinical or independent-test result. The important next step is an appropriately frozen external evaluation.

**Point to:** Pause after each conclusion and invite questions about the data, metrics or trade-off.

**Transition:** Open the Q&A using the presenter guide's suggested answers.

**Evidence:** Sources: Phase 17 and shape-improvement development results.

## Questions you may receive

**Is 0.0981 mV an accuracy of 98.1%?** No. It is a mean absolute voltage error. Forecasting is not a classification task, and no accuracy percentage follows from it.

**Did the new model pass an independent test?** No. Its 0.098096 mV is on development fold 9, which was used previously; the internal holdout was also used for early stopping. The earlier fold-10 test assessed a different, frozen model.

**Why is the 3.9 s pilot not a fair comparison with the main task?** It used less observed history, a different horizon, a patient subset, fewer seeds and different training budgets. Its best exact MAE was about 0.0988158 mV, slightly above 0.0988 despite rounding.

**Why not use 50 Hz everywhere?** It can save compute, but it discards signal content above 25 Hz. The comparison showed a small MAE penalty and a timing improvement on the evaluated fixed ensembles; it does not establish that one rate wins on every metric or dataset.

**What is sn4 and is it cheating?** It repeats level-matched recent cycles estimated from the observed history. It is a causal baseline. The oracle, in contrast, uses true future beat times and is only a diagnostic.

**Did waveform shape and timing become perfect?** No. The blend improved those measures relative to the gated ensemble, but it has visible errors and only a small template edge over sn4. Its fold-9 MAE margin below the requested threshold is about 0.0007 mV.

**Why not claim that the minimum gate preserves beats?** It preserves a minimum coefficient in the skip path, but the learned correction can cancel that contribution in the final output.

**What is next?** Freeze the model and selection rule; evaluate on new patients from an independent setting; measure morphology, timing, lead consistency, subgroup performance and uncertainty including retraining.
