"""Build the complete-study PowerPoint, matching slide PDF and presenter guide.

Run from the repository root with ``uv run --locked python
reports/all_experiments/build_presentation.py``. The PowerPoint contains
editable text/shapes, embedded figures and actual Office speaker notes. The PDF
is rendered from the same slide specifications, not converted from PowerPoint.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reports" / "presentation"))
import pptx_writer  # noqa: E402

pptx_writer.FONT = "Arial"
plt.rcParams["font.family"] = "Liberation Sans"
plt.rcParams["pdf.fonttype"] = 42

W, H = 40 / 3, 7.5
NAVY, TEAL, TEXT = "20324A", "008678", "243446"
LIGHT, GREY, WHITE = "E9F3F4", "667587", "FFFFFF"


@dataclass(frozen=True)
class SlideSpec:
    section: str
    title: str
    say: str
    point: str
    transition: str
    source: str
    takeaway: str = ""
    bullets: tuple[str, ...] = ()
    table: tuple[tuple[str, ...], ...] = ()
    widths: tuple[float, ...] = ()
    image: str = ""
    full_image: bool = False
    side_title: str = ""
    side_text: str = ""
    minutes: float = 1.0
    short_talk: bool = False


SLIDES = [
    SlideSpec(
        "Complete study",
        "Patient-conditioned ECG forecasting",
        "This presentation covers the original PTB-XL study and the later attempts to improve waveform shape. "
        "We predict a continuous 12-lead waveform, not a diagnosis. The main message is that a low average "
        "voltage error and a realistic beat are different goals. The final development blend meets the "
        "requested MAE threshold on fold 9, but it still needs an independent test.",
        "Introduce the two questions: how low is the error, and are the beats actually realistic?",
        "First I will show the observation and forecast windows.",
        "Sources: original Phase 0–19 reports and recent follow-up reports.",
        "Research prototype only; the newer blend has not had an independent test.",
        bullets=(
            "Original study: data, baselines, models and a one-time test",
            "Recent work: longer horizon, sampling rate and waveform shape",
            "The key trade-off: pointwise error versus beat morphology",
        ),
        side_title="Main task",
        side_text="7 s observed\n2.9 s forecast\n12 ECG leads",
        short_talk=True,
    ),
    SlideSpec(
        "Task and design",
        "What do we forecast?",
        "On the main task we observe the first 7 seconds of a 12-lead record and forecast the next "
        "2.9 seconds. At 100 Hz this is 700 input samples and 290 future samples per lead. "
        "The original 100 Hz records have an end conversion artefact, so the final 0.1 seconds are "
        "trimmed. The longer-horizon pilot instead uses six seconds of history and predicts 3.9 seconds.",
        "Point to the blue history, green forecast and small orange trimmed segment.",
        "The different windows lead to different tasks, so their scores are not a fair head-to-head comparison.",
        "Sources: Phases 0 and 3; LONG_HORIZON_PILOT.md.",
        "A longer forecast here necessarily has a shorter observed history.",
        image="task_windows.png",
        short_talk=True,
    ),
    SlideSpec(
        "Study roadmap",
        "The whole experimental sequence",
        "The study was not a single training run. It started with feasibility, data verification, quality "
        "and leakage checks. It fixed metrics and validated a statistical comparison method before screening "
        "model families and objectives. It then assessed robustness and physiology, froze a model, opened the "
        "test fold once, and ran ablations. The recent work is development follow-up, not a new test.",
        "Follow the rows from data and evaluation to training, testing and follow-up.",
        "We start with how the data was prepared safely.",
        "Sources: phase reports 0–19 and the follow-up reports.",
        "Phase 6 preceded Phase 5; Phase 19 consolidated the original documentation.",
        table=(
            ("Phases", "Question answered"),
            ("0–4", "Feasibility, reproducibility, data, quality, leakage"),
            ("6, 5, 7–8", "Metrics, preprocessing, data size, reliable comparisons"),
            ("9–12", "Model families, objectives, tuning and robustness"),
            ("13–19", "Plausibility, error analysis, freeze, test, ablations, report"),
            ("Follow-up", "3.9 s pilot, 100/50 Hz, shape variants, timing warp"),
        ),
        widths=(2.0, 10.1),
        short_talk=True,
    ),
    SlideSpec(
        "Data and leakage",
        "Data quality and patient-level splits",
        "The work used PTB-XL v1.0.3. File hashes were verified; the upstream RECORDS list was not used "
        "because it was malformed. Quality checks removed defective development records and the final "
        "100 milliseconds. Splitting by patient prevents records from the same patient appearing in both "
        "training and evaluation. Labels and future-dependent filtering are excluded from model inputs.",
        "Point to the patient boundary and the history-only rule.",
        "With the data protected, we can ask what baseline predictions can achieve.",
        "Sources: Phases 1, 1.5, 2, 3 and 4.",
        "A patient split avoids direct patient leakage, not every distribution shift.",
        bullets=(
            "Verify files, configuration, seeds and run provenance",
            "Exclude signal defects; trim the last 100 ms",
            "Split patients, not individual records",
            "Use only information available in the observed history",
        ),
        side_title="Clean development",
        side_text="19,571 records\n16,945 patients\nfolds 1–9",
    ),
    SlideSpec(
        "Feasibility · Phase 0",
        "What are sn4 and the oracle?",
        "The flat reference repeats the history median. The sn4 reference estimates a cycle length from "
        "the past, averages up to four level-matched previous cycles, and repeats them; it is causal. "
        "The oracle places historical beat morphology at the true future beat times. It uses future "
        "information, so it is only a diagnostic. In Phase 0 the oracle was about 34% below the flat "
        "median baseline in MAE, showing how much correct timing could matter.",
        "Contrast causal sn4 with the impossible future-informed oracle.",
        "This leads directly to the evaluation problem.",
        "Source: Phase 0 feasibility report; original 7 s → 3 s exploration.",
        "The oracle is not a deployable forecast or a clinical performance claim.",
        bullets=(
            "Flat: repeat the history median for each lead",
            "sn4: average recent cycles and repeat them using history only",
            "Oracle: use the actual future beat times for diagnosis only",
            "Phase 0 MAE: flat 0.1104, sn4 0.1178, oracle 0.0741 mV",
        ),
        side_title="Main insight",
        side_text="Beat shape is\nmore predictable\nthan beat timing",
        short_talk=True,
    ),
    SlideSpec(
        "Evaluation",
        "Why a lower MAE can hide a weakness",
        "A sharp predicted beat that is slightly late creates two errors: the actual beat was missed, and "
        "an extra spike was predicted at the wrong time. A smooth line can avoid those errors and get a "
        "better pointwise score, even though its waveform is not faithful. This is why the study separates "
        "voltage error, timing-tolerant error, beat morphology and beat timing.",
        "Use an imagined true spike and a shifted predicted spike to explain double penalization.",
        "Now we can define the four measurements.",
        "Sources: Phases 0 and 6.",
        "MAE is measured in mV; it is not a classification accuracy percentage.",
        bullets=(
            "Pointwise loss penalizes both a missed and a misplaced spike",
            "A smooth or flat forecast may score well but omit QRS beats",
            "A realistic-looking beat can still be timed incorrectly",
            "Use several complementary metrics, not one number",
        ),
        side_title="Key distinction",
        side_text="Low error\n≠\nrealistic waveform",
        short_talk=True,
    ),
    SlideSpec(
        "Metrics · Phase 6",
        "Four ways to evaluate a forecast",
        "All four metrics are lower when the respective error is smaller. MAE measures voltage error "
        "point by point. DTW-MAE allows a constrained plus-or-minus 100 millisecond alignment. "
        "Template MAE compares representative beat shapes, while beat timing measures capped symmetric "
        "distances between predicted and true R-peaks. Patient-macro scoring gives each patient equal weight.",
        "Read the metric names, and distinguish alignment tolerance from explicit beat timing.",
        "These measures were fixed before the subsequent model comparisons.",
        "Source: Phase 6 evaluation report.",
        "The original decision rule also prevented a statistically worse gatekeeper.",
        table=(
            ("Measure", "Question", "Unit"),
            ("MAE", "How wrong are sample voltages?", "mV"),
            ("DTW-MAE", "How wrong after limited time alignment?", "mV"),
            ("Template MAE", "How different is the median beat shape?", "mV"),
            ("Beat timing", "How far apart are predicted and true beats?", "ms"),
        ),
        widths=(2.6, 7.3, 2.2),
        short_talk=True,
    ),
    SlideSpec(
        "Preprocessing · Phases 5 and 7",
        "Preprocessing and training-data size",
        "The preprocessing study tested filters, scalers, features and augmentation. Most effects were "
        "small. A seeded recheck supported using a causal 0.67 Hz baseline and residual as input channels, "
        "while retaining the raw-millivolt target. The data-size experiment found diminishing MAE gains "
        "and did not fix timing. It also exposed a seeding issue that was corrected before later studies.",
        "Point to the separation between preprocessing inputs and the raw forecast target.",
        "Small improvements require a reliable comparison method.",
        "Sources: Phase 5 preprocessing and Phase 7 data efficiency.",
        "More data and preprocessing did not by themselves recover sharp, well-timed beats.",
        bullets=(
            "Compare filters, scaling, engineered features and augmentation",
            "Use causal baseline/residual input; predict raw mV",
            "More data improved MAE with diminishing returns",
            "Correct a seeding issue before later comparisons",
        ),
        side_title="24 input channels",
        side_text="12 baseline\n+\n12 residual",
    ),
    SlideSpec(
        "Validation · Phase 8",
        "How we reduce false wins",
        "Training randomness can make small differences look convincing. In the study's false-win probe, "
        "the old procedure declared wins between identical configurations 41% of the time. The revised "
        "comparison used six runs per arm and a bootstrap over runs and patients; the probe fell to 2.8%. "
        "Fold 9 screened models and nine-fold cross-validation confirmed selected candidates.",
        "Emphasize that the percentages describe this particular false-win experiment.",
        "We can now compare the model families under the same loss.",
        "Source: Phase 8 validation report.",
        "Later patient-only intervals condition on fixed ensembles and are a different procedure.",
        bullets=(
            "Use six independently seeded runs per arm",
            "Bootstrap over runs and patients in original comparisons",
            "Screen on fold 9, then confirm finalists with 9-fold CV",
            "Do not interpret tiny MAE changes without uncertainty",
        ),
        side_title="False-win probe",
        side_text="41%\n→\n2.8%",
    ),
    SlideSpec(
        "Models · Phase 9",
        "Five model families under L1 loss",
        "These are six-seed ensemble scores from the same fold-9 screening stage. CNN-LSTM had the lowest "
        "pointwise MAE, but its template and timing scores show poor beat fidelity relative to sn4. "
        "PatchTST was a reduced CPU configuration; these results do not characterize every possible "
        "Transformer or PatchTST. An archived TFT experiment had different settings and is not included "
        "as a directly comparable Phase 9 arm.",
        "Compare CNN-LSTM's MAE with its template and timing, then compare sn4.",
        "The shortlist was checked across nine patient-level folds.",
        "Source: Phase 9; six-seed fold-9 ensembles, errors in mV except timing.",
        "Best pointwise MAE did not imply the best waveform.",
        table=(
            ("Family", "MAE", "Template", "Timing"),
            ("CNN", "0.0952", "0.1050", "259 ms"),
            ("LSTM", "0.1021", "0.1045", "254 ms"),
            ("CNN-LSTM", "0.0874", "0.1288", "267 ms"),
            ("Reduced PatchTST", "0.0951", "0.1160", "276 ms"),
            ("Transformer", "0.0922", "0.1090", "283 ms"),
            ("sn4 baseline", "0.1218", "0.0642", "89 ms"),
        ),
        widths=(4.5, 2.5, 2.5, 2.6),
        short_talk=True,
    ),
    SlideSpec(
        "Confirmation · Phase 9",
        "Cross-validation confirmed the trade-off",
        "The original study confirmed CNN-LSTM, Transformer and the CNN reference in nine-fold CV, "
        "with a three-seed ensemble for each fold. CNN-LSTM's mean MAE was 0.0866 mV versus 0.0940 "
        "for CNN and was lower in all nine folds. But its beat-template error was worse. Predicting only "
        "the eight independent leads and deriving the rest also increased MAE, so 12 outputs were kept.",
        "Distinguish these CV means from the previous slide's six-seed fold-9 scores.",
        "The next experiment changed the objective and model head rather than only the architecture.",
        "Source: Phase 9 stages C and D.",
        "No L1 family satisfied the complete pre-registered win rule against sn4.",
        bullets=(
            "CNN-LSTM CV MAE 0.0866 mV; CNN 0.0940 mV",
            "CNN-LSTM improved MAE in 9 of 9 folds",
            "Its beat-template error was still substantially worse",
            "An 8-lead output variant increased MAE; keep 12 leads",
        ),
        side_title="Confirmation",
        side_text="9 folds\n3 seeds per fold\npatient-level",
    ),
    SlideSpec(
        "Model architecture",
        "The causal sn4-gated CNN-LSTM",
        "The observed history follows two paths. One computes the causal sn4 repeated-cycle forecast. "
        "The other creates causal baseline and residual channels, then applies convolutions and a two-layer "
        "LSTM. The hidden representation predicts a gate and a correction. The output is sigmoid gate "
        "times sn4 plus the correction; no true future information enters either path.",
        "Trace both arrows from the 7-second history into the final forecast.",
        "We compare this model with alternatives trained under different objectives.",
        "Sources: Phases 10 and 16; gated_baseline.py.",
        "The final Phase 16 network used hidden size 128 and a six-seed ensemble.",
        image="model_overview.png",
        short_talk=True,
    ),
    SlideSpec(
        "Objectives · Phase 10",
        "Changing the objective and skip path",
        "Phase 10 compared plain L1, a derivative penalty, a spectral objective and sn4 gating for "
        "CNN-LSTM. The spectral objective helped morphology and timing at an MAE cost versus L1. "
        "The gated network improved both MAE and gatekeepers against the plain L1 model across CV, "
        "but sn4 alone still had better morphology and timing. The derivative objective did not help.",
        "Read across each row rather than ranking on MAE alone.",
        "The team then tuned the model and checked whether that choice held across folds.",
        "Source: Phase 10; nine-fold means, three-seed ensembles per fold.",
        "Gating improved on plain L1, but did not solve the sn4 shape/timing gap.",
        table=(
            ("Forecast", "MAE", "Template", "Timing"),
            ("Plain L1", "0.0866", "0.1310", "270 ms"),
            ("Spectral", "0.0873", "0.0917", "118 ms"),
            ("sn4-gated", "0.0850", "0.0881", "109 ms"),
            ("sn4", "0.1167", "0.0648", "88 ms"),
        ),
        widths=(4.5, 2.5, 2.5, 2.6),
        short_talk=True,
    ),
    SlideSpec(
        "Tuning and robustness",
        "Why the final hidden size was 128",
        "The fold-9 tuning result initially favored hidden size 256, by about 0.00077 mV MAE. "
        "Nine-fold confirmation then found worse template error in eight of nine folds and worse "
        "timing in all nine, so the final model reverted to 128. Robustness checks also found weaknesses "
        "for AF/flutter and a missing lead II. The detailed Phase 12–15 analyses mainly used hidden 256.",
        "Point from the fold-9 improvement to the cross-validation reversal.",
        "The plausible-looking output still needed a physiological check.",
        "Sources: Phases 11 and 12; decision D12.1.",
        "The final hidden-128 model must not be conflated with hidden-256 analyses.",
        bullets=(
            "Hidden 256 slightly improved fold-9 MAE",
            "CV: worse morphology in 8/9 folds; timing in 9/9",
            "Freeze hidden 128 before the original fold-10 test",
            "Irregular rhythms and a missing lead II remain difficult",
        ),
        side_title="Decision",
        side_text="256 on fold 9\n↓\n128 after CV",
    ),
    SlideSpec(
        "Plausibility · Phases 13–15",
        "What the error analyses found",
        "In the analyzed hidden-256 configuration, predicted beats were strongly damped, about 28% of "
        "reference amplitude, and limb-lead relations failed the study's criterion in 19% of records. "
        "AF/flutter, hypertrophy, pacing and baseline wander were associated with difficult cases. "
        "Benefits over plain L1 were concentrated in periodic histories, and the gate tracked periodicity. "
        "These observations are associations, not clinical diagnoses.",
        "Emphasize amplitude and lead relations as failure modes that MAE alone misses.",
        "Next comes the freeze and the original one-time test.",
        "Sources: Phases 13, 14 and 15; hidden-256 analyses.",
        "Promising aggregate scores do not establish physiological or clinical validity.",
        bullets=(
            "Strong beat attenuation and some broken limb-lead relations",
            "Irregular rhythm, pacing and baseline wander can be difficult",
            "Benefits were strongest for more periodic histories",
            "Subgroup associations are not individual clinical conclusions",
        ),
        side_title="Analyzed model",
        side_text="≈28% amplitude\n19% lead-relation\nviolations",
    ),
    SlideSpec(
        "Final protocol · Phase 16",
        "Freeze before opening the test fold",
        "Before the original test, the selected hidden-128 architecture, preprocessing and six seed "
        "weights were frozen and their hashes recorded. The model was trained using folds 1–9, with "
        "patient-level separation from fold 10. Phase 17 opened fold 10 once for the locked analysis. "
        "Because that fold is now known, it is not a fresh test for today's shape-preserving blend.",
        "Point to the sequence freeze, hash, then one-time test.",
        "Here are the original test results, kept separate from the later fold-9 results.",
        "Sources: Phases 16 and 17.",
        "The later 12-model blend has never been evaluated in that original test.",
        bullets=(
            "Freeze hidden-128 architecture and six model weights",
            "Record hashes before opening fold 10",
            "Train on folds 1–9; test on held-out fold-10 patients",
            "The later blend is a separate development experiment",
        ),
        side_title="One-time test",
        side_text="2,198 records\n1,904 patients\nfold 10",
    ),
    SlideSpec(
        "Original test · Phase 17",
        "The frozen model on fold 10",
        "On 24 November 2026, the original gated ensemble achieved MAE 0.0850 mV on fold 10. "
        "It beat the flat and plain L1 "
        "CNN-LSTM references under the original statistical rule, but sn4 remained better on template "
        "shape and beat timing. These rows are ensemble scores; the primary run-and-patient bootstrap "
        "compares individual runs and does not necessarily equal subtraction of ensemble rows.",
        "Read the final and sn4 rows across all columns, not only the first number.",
        "Ablations explain why the model traded morphology for pointwise performance.",
        "Source: Phase 17; one-time fold-10 test; mV except timing.",
        "This is the original model's test, not a test of the recent blend.",
        table=(
            ("Forecast", "MAE", "Template", "Timing"),
            ("Original gated", "0.0850", "0.0902", "110 ms"),
            ("Plain CNN-LSTM", "0.0861", "0.1363", "270 ms"),
            ("Flat", "0.1207", "0.1055", "299 ms"),
            ("sn4", "0.1239", "0.0660", "88 ms"),
        ),
        widths=(4.5, 2.5, 2.5, 2.6),
        short_talk=True,
    ),
    SlideSpec(
        "Ablations · Phase 18",
        "Which components mattered?",
        "The fold-9 ablation used hidden 256, not the frozen hidden-128 model. Removing the gate kept "
        "sn4-like morphology and timing, but increased MAE by about 0.0161 mV in the run-level comparison. "
        "Giving sn4 only as an input rather than a skip path lost most of the timing benefit. "
        "Raw input improved MAE on this one fold, but that result was not confirmed in nine-fold CV.",
        "Highlight the gate as a shape-versus-MAE trade-off and the skip path as a timing contribution.",
        "These findings motivated the later shape-preserving experiments.",
        "Source: Phase 18; six seeds, hidden 256, fold 9.",
        "The ablations did not retroactively change the frozen Phase 16 model.",
        bullets=(
            "No gate: better morphology/timing, but higher MAE",
            "sn4 as input only: timing approximately 264 ms",
            "Skip connection supplies much of the timing structure",
            "Raw input helped one fold; not confirmed by CV",
        ),
        side_title="No gate vs gated",
        side_text="+0.0161 mV MAE\n−0.0291 template\n−37.2 ms timing",
    ),
    SlideSpec(
        "Longer horizon",
        "Exploratory 6 s → 3.9 s pilot",
        "To lengthen the forecast within a 9.9-second usable recording, the team shortened history "
        "to six seconds. The pilot compared 100 and 50 Hz, hidden sizes and increasing data and epoch "
        "budgets. All rows used the same 300 fold-9 patients, with two seeds. The largest 50 Hz run "
        "had MAE approximately 0.0988158 mV, slightly above 0.0988 even though it rounds to 0.0988.",
        "Point to the exact threshold caveat rather than only the rounded table value.",
        "More training improved pointwise error, but did not improve every metric.",
        "Source: LONG_HORIZON_PILOT.md; 300 fold-9 patients, two seeds.",
        "Exact best pilot MAE 0.0988158 mV is slightly above the 0.0988 target.",
        table=(
            ("Setting", "Train patients", "Max epochs", "MAE", "Template"),
            ("100 Hz / h128", "400", "3", "0.1083", "0.0771"),
            ("50 Hz / h128", "400", "3", "0.1083", "0.0771"),
            ("100 Hz / h64", "400", "3", "0.1090", "0.0776"),
            ("50 Hz / h64", "400", "3", "0.1089", "0.0800"),
            ("100 Hz / h128", "1,500", "10", "0.1011", "0.0862"),
            ("50 Hz / h128", "1,500", "10", "0.1008", "0.0857"),
            ("100 Hz / h128", "2,000", "20", "0.0997", "0.0887"),
            ("50 Hz / h128", "2,000", "20", "0.098816", "0.0889"),
        ),
        widths=(3.6, 2.7, 2.2, 1.7, 1.9),
        short_talk=True,
    ),
    SlideSpec(
        "Longer horizon",
        "Pilot findings and fair comparison",
        "As training size and epoch budget increased in this exploratory pilot, pointwise MAE fell "
        "while template error increased. The largest-run 50 Hz value was only slightly lower than the "
        "100 Hz value, with two seeds on one development subset; it does not establish a general "
        "sampling-rate winner. Different task windows, patients and budgets prevent directly ranking "
        "the pilot against the 7-second to 2.9-second full-data experiment.",
        "Explain that fewer observed seconds and a longer prediction are a different forecasting task.",
        "The user chose the main 7-second history for the full training follow-up.",
        "Source: LONG_HORIZON_PILOT.md.",
        "The pilot is exploratory, not a head-to-head test of horizon length.",
        bullets=(
            "More training lowered MAE but increased template error",
            "Two seeds and 300 patients limit the conclusion",
            "50 Hz was not established as generally superior",
            "Do not compare pilot and main-task scores as a fair ranking",
        ),
        side_title="Task trade-off",
        side_text="6 s history\n3.9 s forecast\nvs 7 s → 2.9 s",
    ),
    SlideSpec(
        "Full-data follow-up",
        "Training the 7 s → 2.9 s models",
        "On 29 November 2026, the full-data experiment trained gated CNN-LSTMs on folds 1–8 after reserving a "
        "20% patient holdout. There were 13,904 training records, 3,488 holdout records and 2,179 "
        "fold-9 evaluation records. Models used hidden 128, two LSTM layers, L1 loss, AdamW at 0.001, "
        "batch 64, at most 100 epochs and patience 5. Each setting averaged six seeds.",
        "Distinguish the internal holdout from fold 9.",
        "We then compare two sampling rates on the same evaluation grid.",
        "Source: full_7s_2p9s/REPORT.md.",
        "Fold 9 is development data, not a fresh independent test.",
        table=(
            ("Partition", "Records", "Patients", "Purpose"),
            ("Train, folds 1–8", "13,904", "12,006", "Fit weights"),
            ("Patient holdout", "3,488", "3,001", "Early stop / select"),
            ("Fold 9", "2,179", "1,938", "Development evaluation"),
        ),
        widths=(3.7, 2.1, 2.1, 4.2),
    ),
    SlideSpec(
        "Full-data follow-up",
        "100 Hz versus 50 Hz",
        "Both six-seed gated ensembles were evaluated on the 100 Hz grid. The 100 Hz model had lower "
        "MAE by about 0.0007 mV; 50 Hz had about 4.9 ms lower timing error in this fixed-ensemble "
        "patient bootstrap. History and target were anti-alias filtered separately for the 50 Hz path, "
        "and its forecast was upsampled for scoring. Information above 25 Hz is lost.",
        "Point to the mixed result: better MAE at 100 Hz, better timing at 50 Hz.",
        "Both still produced overly smooth beats compared with sn4.",
        "Source: full_7s_2p9s/REPORT.md; development fold 9.",
        "100 Hz preserves high-frequency content; 50 Hz is a speed–information trade-off.",
        table=(
            ("Forecast", "MAE", "Template", "Timing"),
            ("100 Hz gated", "0.08593", "0.08829", "109.5 ms"),
            ("50 Hz gated", "0.08659", "0.08764", "104.5 ms"),
            ("sn4 reference", "0.12201", "0.06425", "89.1 ms"),
        ),
        widths=(4.5, 2.5, 2.5, 2.6),
        short_talk=True,
    ),
    SlideSpec(
        "Qualitative comparison",
        "See the waveform weakness",
        "These plots show the same preselected median gated-error example in both columns, for leads II "
        "and V2. Grey is the final second of history; black is the true future; the dashed line is the "
        "prediction. The original gated output is smooth. The selected blend restores visible "
        "oscillations, but many beats are still too small, inverted or mistimed. One example cannot "
        "establish average performance.",
        "Point to the red 7-second boundary and then compare the same true spikes across columns.",
        "We tried two changes to the sn4 contribution to explore this weakness.",
        "Source: saved predictions; ECG 5139, median gated-record-MAE example.",
        "The blend is sharper in places, but important timing and amplitude errors remain.",
        image="two_lead_comparison.png",
        short_talk=True,
    ),
    SlideSpec(
        "Shape improvements",
        "Minimum gate and no-gate variants",
        "The shape follow-up was documented on 30 November 2026. "
        "The original model multiplies sn4 by a sigmoid gate before adding a correction. "
        "The minimum-gate version raises that multiplier to between 0.5 and 1. The additive "
        "version removes the gate and adds the correction directly to sn4. All were trained with "
        "six seeds and the same main-task split. A minimum skip coefficient does not guarantee "
        "minimum final amplitude, because the correction may cancel it.",
        "Read the three equations and explicitly mention the possible cancellation.",
        "The internal holdout was then used to choose a trade-off.",
        "Source: shape_improvement/REPORT.md.",
        "These are different models; the gate floor does not guarantee preserved final beats.",
        table=(
            ("Variant", "Forecast"),
            ("Original gated", "sigmoid(g) × sn4 + correction"),
            ("Minimum gate 0.5", "(0.5 + 0.5 × sigmoid(g)) × sn4 + correction"),
            ("Additive / no gate", "sn4 + correction"),
        ),
        widths=(4.0, 8.1),
    ),
    SlideSpec(
        "Shape improvements",
        "How the blend was selected",
        "The selection searched the component ensembles and a grid of weighted blends using the internal "
        "holdout. It chose the lowest template MAE subject to holdout MAE at most 0.0968 mV, leaving "
        "a 0.002 mV buffer below the user's 0.0988 target. The winner was 90% of the six-seed additive "
        "ensemble plus 10% of the six-seed gated ensemble: 12 trained models in total. Its holdout MAE "
        "was 0.09624. The holdout also drove early stopping, and component fold-9 scores were already seen.",
        "Point to the constraint, then the 90/10 weights and the 12-model cost.",
        "The following development-fold chart shows the resulting trade-off.",
        "Source: shape selection summary and shape_improvement/REPORT.md.",
        "Holdout-based selection was not a blinded, independent study.",
        bullets=(
            "Choose lowest holdout template MAE with MAE ≤ 0.0968 mV",
            "Selected: 90% additive ensemble + 10% gated ensemble",
            "Six seeds in each ensemble: 12 trained models total",
            "Holdout MAE 0.09624 mV; same holdout used for early stopping",
        ),
        side_title="Target buffer",
        side_text="0.0988 mV\n− 0.0020 mV\n= 0.0968 mV",
        short_talk=True,
    ),
    SlideSpec(
        "Shape improvements",
        "Development results: a real trade-off",
        "On development fold 9, the chosen blend had MAE 0.098096 mV, template MAE 0.063231 mV "
        "and timing 89.19 ms. The original gated ensemble had lower MAE, 0.085932, but worse template "
        "and timing. The minimum-gate model is a more conservative MAE trade-off. The chosen blend is "
        "only 0.000704 mV below the requested threshold, so this is not a guaranteed result on new data.",
        "First compare the MAE bars to the dashed target, then compare template and timing.",
        "We will inspect every output lead in three preselected examples.",
        "Sources: saved shape-selection summary and warp result; fold 9.",
        "The blend improves shape and timing versus gated, at the cost of higher MAE.",
        image="metric_comparison.png",
        short_talk=True,
    ),
    SlideSpec(
        "Twelve-lead examples",
        "All 12 leads: lower-error example",
        "This is ECG 19978, selected around the 10th percentile of the original gated model's "
        "record-level MAE. The grey history ends at the red dotted line, black is the true future "
        "and teal dashed is the chosen blend. Every panel has its own vertical scale. The record "
        "was selected by the original model's error, not because the blend was known to improve it.",
        "Show the boundary at seven seconds, then point to the lead labels and compare predicted versus true peaks.",
        "The next example is at the median of the original model's error distribution.",
        "Source: saved fold-9 predictions; ECG 19978, gated-error q10.",
        image="all_leads_q10.png",
        full_image=True,
    ),
    SlideSpec(
        "Twelve-lead examples",
        "All 12 leads: median-error example",
        "This is ECG 5139, the original gated model's median-error example. The chosen blend adds "
        "oscillatory structure, but it can miss, invert or mis-time real complexes. In some leads "
        "the mismatch is substantial. This figure is qualitative; it is not a measure of how often "
        "the model works across patients.",
        "Follow one lead across the 7-second boundary, then point out a mismatched peak.",
        "The final example comes from the high-error end of the original model's distribution.",
        "Source: saved fold-9 predictions; ECG 5139, gated-error q50.",
        image="all_leads_q50.png",
        full_image=True,
        short_talk=True,
    ),
    SlideSpec(
        "Twelve-lead examples",
        "All 12 leads: higher-error example",
        "This is ECG 15125, selected around the 90th percentile of the original gated model's "
        "record-level MAE. It is included to avoid showing only favorable records. Compare the black "
        "future to the teal dashed prediction lead by lead. The q90 label describes the gated model's "
        "record error, not the blend's percentile or a clinical severity ranking.",
        "Emphasize the independent y-axis scales and visible failure cases.",
        "We now return to population-level comparisons and uncertainty.",
        "Source: saved fold-9 predictions; ECG 15125, gated-error q90.",
        image="all_leads_q90.png",
        full_image=True,
    ),
    SlideSpec(
        "Uncertainty",
        "What the confidence intervals say",
        "For the chosen blend minus gated ensemble, the fixed-ensemble patient bootstrap estimated "
        "MAE plus 0.01216 mV, template minus 0.02506 mV and timing minus 20.27 ms. "
        "Against sn4, template improved by only about 0.00102 mV and the timing interval included zero. "
        "These intervals sample patients, not training seeds, and do not correct for the full history "
        "of development and selection.",
        "Separate the substantial change versus gated from the small template edge over sn4.",
        "A further attempt to correct timing did not improve the result.",
        "Source: shape_selection/summary.json; 2,000 patient-cluster resamples.",
        "These intervals condition on fixed ensembles; fold 9 has been reused.",
        table=(
            ("Chosen − gated", "Difference", "95% patient interval"),
            ("MAE", "+0.01216 mV", "+0.01116 to +0.01311"),
            ("Template MAE", "−0.02506 mV", "−0.02683 to −0.02314"),
            ("Beat timing", "−20.27 ms", "−22.65 to −18.04"),
        ),
        widths=(4.0, 3.0, 5.1),
    ),
    SlideSpec(
        "Negative follow-up",
        "A learned timing warp did not help",
        "A separate six-seed model learned a bounded global time shift up to plus or minus 200 ms "
        "and a rate scale up to plus or minus 8%, followed by a learned correction. The timing head "
        "started at identity, but the correction network was randomly initialized, not a pretrained "
        "additive network. Fold-9 MAE was 0.10552 mV, template 0.06502 mV and timing 89.89 ms. "
        "The observations do not prove why it underperformed.",
        "Compare the warp numbers with the chosen blend, and avoid claiming a proven failure cause.",
        "The remaining limitations determine what a responsible next experiment should do.",
        "Source: shape_improvement/REPORT.md; saved warp result; fold 9.",
        "The warp was a negative result and was not added to the blend.",
        bullets=(
            "Learn shift up to ±200 ms and scale up to ±8%",
            "Timing starts at identity; correction is randomly initialized",
            "Fold-9 MAE 0.10552 mV; template 0.06502 mV",
            "Beat timing 89.89 ms; underperformance cause is unknown",
        ),
        side_title="Best checkpoints",
        side_text="13–27 epochs\nsix seeds\nL1 objective",
        short_talk=True,
    ),
    SlideSpec(
        "Limitations",
        "What we cannot claim",
        "The blend has no fresh independent test: fold 9 was used during development and fold 10 "
        "was opened for the earlier model. The observed MAE margin below target is only about "
        "0.0007 mV. Patient-only intervals exclude retraining variation. Stronger morphology does "
        "not mean correct timing, consistent leads or clinical safety. The 12-model blend also "
        "increases inference cost, and 50 Hz loses high-frequency signal content.",
        "Say these limitations explicitly before any conclusion.",
        "Here is a practical and testable plan for what should happen next.",
        "Sources: follow-up reports and Phase 13 plausibility.",
        "No clinical validation, no fresh external test, and no guaranteed threshold.",
        bullets=(
            "Fold 9 was reused; fold 10 is no longer a fresh test",
            "Only ~0.0007 mV below the MAE target on development data",
            "Timing, amplitude and lead consistency remain weaknesses",
            "Fixed-ensemble intervals omit training-seed variability",
        ),
        side_title="Deployment",
        side_text="Not validated\nfor clinical use\nor decisions",
        short_talk=True,
    ),
    SlideSpec(
        "Next steps and reproduction",
        "What to do next",
        "First freeze the candidate, selection rule and metrics before using a genuinely independent "
        "external or prospective patient cohort. Report all four metrics, subgroup performance, lead "
        "consistency and uncertainty including retraining. Then test a timing-aware or probabilistic "
        "method and evaluate compute cost. The repository README and phase reports contain exact "
        "commands; saved checkpoints and predictions are in Git-ignored results.",
        "Start with an independent test, not another round of choosing on fold 9.",
        "I will finish with the three conclusions to remember.",
        "Sources: all_experiments/README.md and linked phase/follow-up reports.",
        "A new external cohort is needed before making a generalization claim.",
        bullets=(
            "Freeze the candidate and test on a genuinely new patient cohort",
            "Report all four metrics, lead consistency and subgroups",
            "Evaluate timing-aware / probabilistic methods and compute cost",
            "Use the report and README for commands and detailed evidence",
        ),
        side_title="Reproduce",
        side_text="Data + locked env\ntraining scripts\nsaved predictions",
    ),
    SlideSpec(
        "Conclusion",
        "Three things to remember",
        "First, the original model generalized to the one-time fold-10 test for pointwise error, "
        "but lost to sn4 on beat shape and timing. Second, the later blend improved the shape and "
        "timing trade-off on development fold 9 while just meeting the requested MAE threshold. "
        "Third, that improvement is not a clinical or independent-test result. The important next "
        "step is an appropriately frozen external evaluation.",
        "Pause after each conclusion and invite questions about the data, metrics or trade-off.",
        "Open the Q&A using the presenter guide's suggested answers.",
        "Sources: Phase 17 and shape-improvement development results.",
        "Promising research result; independent and clinical validation remain open.",
        bullets=(
            "Original test: low MAE, but beat shape/timing still lagged sn4",
            "Development blend: better shape/timing, higher MAE",
            "Next: freeze, independently test, and check real-world safety",
        ),
        side_title="Q&A",
        side_text="Task\nMetrics\nTrade-offs\nLimitations",
        short_talk=True,
    ),
]


def line_width(text: str, size: float, bold: bool) -> float:
    if not text:
        return 0
    prop = FontProperties(family="Liberation Sans", weight="bold" if bold else "normal")
    return TextPath((0, 0), text, size=size, prop=prop).get_extents().width / 72


def wrap(text: str, width: float, size: float, bold: bool = False) -> list[str]:
    result = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            trial = f"{line} {word}".strip()
            if line and line_width(trial, size, bold) > width:
                result.append(line)
                line = word
            else:
                line = trial
        result.append(line)
    return result


class Canvas:
    def __init__(self, slide):
        self.slide = slide
        self.fig = plt.figure(figsize=(W, H), facecolor="white")
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.set_autoscale_on(False)
        self.ax.axis("off")

    def rect(self, x, y, w, h, fill):
        self.slide.shape(x, y, w, h, fill=fill)
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=f"#{fill}", edgecolor="none"))

    def text(self, x, y, w, h, text, size=16, color=TEXT, bold=False, align="l"):
        lines = wrap(text, w - 0.12, size, bold)
        line_h = (size * 1.18 + 4) / 72
        if len(lines) * line_h > h + 0.08:
            raise ValueError(f"text does not fit: {text!r} in {w}×{h}")
        self.slide.text(
            x,
            y,
            w,
            h,
            lines,
            size=size,
            color=color,
            bullet=False,
            bold=bold,
            align=align,
            inset=0.02,
            autofit=False,
        )
        for i, line in enumerate(lines):
            tx = x + 0.04 if align == "l" else x + w / 2
            self.ax.text(
                tx,
                y + 0.065 + i * line_h,
                line,
                color=f"#{color}",
                fontsize=size,
                weight="bold" if bold else "normal",
                va="top",
                ha="left" if align == "l" else "center",
            )

    def image(self, path, x, y, w, h):
        self.slide.image(path, x, y, w, h)
        with Image.open(path) as im:
            pw, ph = im.size
            scale = min(w / pw, h / ph)
            iw, ih = pw * scale, ph * scale
            ox = x + (w - iw) / 2
            self.ax.imshow(
                im.copy(),
                extent=(ox, ox + iw, y + ih, y),
                origin="upper",
                aspect="auto",
                interpolation="antialiased",
            )


def draw_table(canvas: Canvas, spec: SlideSpec):
    if len(spec.widths) != len(spec.table[0]) or abs(sum(spec.widths) - 12.1) > 0.01:
        raise ValueError(f"invalid table widths for {spec.title}")
    if any(len(row) != len(spec.widths) for row in spec.table):
        raise ValueError(f"invalid table row for {spec.title}")
    row_h = min(0.62, 4.25 / len(spec.table))
    size = 16 if len(spec.table) <= 6 else 14.5
    y = 1.62
    for r, row in enumerate(spec.table):
        x = 0.62
        for value, width in zip(row, spec.widths, strict=True):
            fill = NAVY if r == 0 else ("F1F6F7" if r % 2 == 0 else "FFFFFF")
            canvas.rect(x, y, width, row_h, fill)
            canvas.text(
                x + 0.08,
                y + 0.06,
                width - 0.16,
                row_h - 0.1,
                value,
                size=size,
                color=WHITE if r == 0 else TEXT,
                bold=r == 0,
            )
            x += width
        y += row_h


def draw_bullets(canvas: Canvas, spec: SlideSpec):
    x, y = 0.78, 1.64
    width = 6.95 if spec.side_title else 11.6
    for bullet in spec.bullets:
        lines = wrap(bullet, width - 0.45, 19)
        height = len(lines) * (19 * 1.18 + 4) / 72 + 0.10
        canvas.rect(x, y + 0.19, 0.10, 0.10, TEAL)
        canvas.text(x + 0.27, y, width - 0.28, height, bullet, size=19)
        y += height + 0.26
    if y > 6.1:
        raise ValueError(f"bullets exceed content area on {spec.title}")
    if spec.side_title:
        canvas.rect(8.35, 1.75, 4.15, 3.35, LIGHT)
        canvas.text(8.62, 2.02, 3.6, 0.5, spec.side_title.upper(), size=13, color=TEAL, bold=True)
        canvas.text(8.62, 2.67, 3.6, 2.2, spec.side_text, size=22, color=NAVY, bold=True)


def build_slide(deck, spec: SlideSpec, index: int):
    slide = deck.add()
    canvas = Canvas(slide)
    if spec.full_image:
        canvas.image(HERE / "figures" / spec.image, 0.15, 0.07, W - 0.3, 7.12)
        canvas.text(0.35, 7.20, 11.6, 0.25, spec.source, size=8.5, color=GREY)
        canvas.text(12.25, 7.20, 0.5, 0.25, str(index), size=8.5, color=GREY, align="ctr")
    else:
        canvas.text(0.62, 0.17, 11.8, 0.32, spec.section.upper(), size=11, color=TEAL, bold=True)
        canvas.text(0.62, 0.51, 12.1, 0.63, spec.title, size=27, color=NAVY, bold=True)
        canvas.rect(0.62, 1.29, 12.1, 0.025, "CAD9DE")
        if spec.image:
            canvas.image(HERE / "figures" / spec.image, 0.62, 1.46, 12.1, 4.63)
        elif spec.table:
            draw_table(canvas, spec)
        else:
            draw_bullets(canvas, spec)
        if spec.takeaway:
            canvas.rect(0.62, 6.27, 12.1, 0.52, LIGHT)
            canvas.text(0.78, 6.32, 11.8, 0.42, spec.takeaway, size=14, color=NAVY, bold=True)
        canvas.text(0.62, 7.02, 11.5, 0.3, spec.source, size=8.5, color=GREY)
        canvas.text(12.22, 7.02, 0.5, 0.3, str(index), size=9, color=GREY, align="ctr")
    slide.notes = (
        f"SLIDE {index}: {spec.title}\n"
        f"PURPOSE: {spec.section}\n"
        f"SAY: {spec.say}\n"
        f"POINT TO: {spec.point}\n"
        f"TRANSITION: {spec.transition}\n"
        f"SOURCE: {spec.source}\n"
        f"TIMING: approximately {spec.minutes:g} minute(s)"
    )
    return canvas.fig


def build_guide():
    short = ", ".join(str(i) for i, spec in enumerate(SLIDES, 1) if spec.short_talk)
    lines = [
        "# Presenter guide: the complete ECG forecasting study",
        "",
        f"The deck has {len(SLIDES)} slides. Allow about 35–45 minutes plus questions; "
        f"for a 15–20 minute overview use slides **{short}**. "
        "Use the full report when the audience wants every phase and quantitative detail.",
        "",
        "## Before presenting",
        "",
        "1. Open [PRESENTATION.pptx](PRESENTATION.pptx) in PowerPoint. Open **View → Notes** "
        "to read each slide's script; use **Slide Show → Presenter View** to see it privately "
        "while presenting. The [slide PDF](SLIDES.pdf) has the same slide content but no notes.",
        "2. Explain the task and units first. MAE is voltage error in mV, not a percentage accuracy.",
        "3. Keep the original one-time fold-10 test separate from the newer fold-9 development blend.",
        "4. On ECG figures, explain grey history, black true future, dashed forecast, the 7 s boundary "
        "and independent vertical scales. Point out mistakes, not only favorable examples.",
        "5. End with the absence of a fresh independent test and the lack of clinical validation.",
        "",
        "## Slide-by-slide speaking notes",
        "",
    ]
    for index, spec in enumerate(SLIDES, 1):
        lines.extend(
            [
                f"### {index}. {spec.title} ({spec.minutes:g} min)",
                "",
                f"**Say:** {spec.say}",
                "",
                f"**Point to:** {spec.point}",
                "",
                f"**Transition:** {spec.transition}",
                "",
                f"**Evidence:** {spec.source}",
                "",
            ]
        )
    lines.extend(
        [
            "## Questions you may receive",
            "",
            "**Is 0.0981 mV an accuracy of 98.1%?** No. It is a mean absolute voltage "
            "error. Forecasting is not a classification task, and no accuracy percentage "
            "follows from it.",
            "",
            "**Did the new model pass an independent test?** No. Its 0.098096 mV is on "
            "development fold 9, which was used previously; the internal holdout was also "
            "used for early stopping. The earlier fold-10 test assessed a different, frozen model.",
            "",
            "**Why is the 3.9 s pilot not a fair comparison with the main task?** It used "
            "less observed history, a different horizon, a patient subset, fewer seeds and "
            "different training budgets. Its best exact MAE was about 0.0988158 mV, slightly "
            "above 0.0988 despite rounding.",
            "",
            "**Why not use 50 Hz everywhere?** It can save compute, but it discards "
            "signal content above 25 Hz. The comparison showed a small MAE penalty and "
            "a timing improvement on the evaluated fixed ensembles; it does not establish "
            "that one rate wins on every metric or dataset.",
            "",
            "**What is sn4 and is it cheating?** It repeats level-matched recent cycles "
            "estimated from the observed history. It is a causal baseline. The oracle, "
            "in contrast, uses true future beat times and is only a diagnostic.",
            "",
            "**Did waveform shape and timing become perfect?** No. The blend improved "
            "those measures relative to the gated ensemble, but it has visible errors "
            "and only a small template edge over sn4. Its fold-9 MAE margin below the "
            "requested threshold is about 0.0007 mV.",
            "",
            "**Why not claim that the minimum gate preserves beats?** It preserves a "
            "minimum coefficient in the skip path, but the learned correction can cancel "
            "that contribution in the final output.",
            "",
            "**What is next?** Freeze the model and selection rule; evaluate on new "
            "patients from an independent setting; measure morphology, timing, lead "
            "consistency, subgroup performance and uncertainty including retraining.",
            "",
        ]
    )
    (HERE / "PRESENTER_GUIDE.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    deck = pptx_writer.Deck("PTB-XL ECG forecasting: complete study", "PTB-XL study")
    with PdfPages(HERE / "SLIDES.pdf") as pdf:
        for index, spec in enumerate(SLIDES, 1):
            figure = build_slide(deck, spec, index)
            pdf.savefig(figure)
            plt.close(figure)
    deck.save(HERE / "PRESENTATION.pptx")
    build_guide()
    print(f"Built {len(SLIDES)} slides with notes, matching PDF and presenter guide in {HERE}")


if __name__ == "__main__":
    main()
