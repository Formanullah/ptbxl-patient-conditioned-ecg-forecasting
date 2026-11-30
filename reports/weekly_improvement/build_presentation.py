"""Build this week's presentation (PowerPoint with notes, slide PDF, presenter guide).

Reuses the slide renderer in ``reports/all_experiments/build_presentation.py`` and
keeps only the slides about this week's experiments. Run from the repository root:
``uv run --locked python reports/weekly_improvement/build_presentation.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "all_experiments" / "build_presentation.py"
_spec = importlib.util.spec_from_file_location("full_deck", SOURCE)
deck = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = deck  # dataclasses look up their defining module
_spec.loader.exec_module(deck)

by_title = {s.title: s for s in deck.SLIDES}

title = replace(
    deck.SLIDES[0],
    section="This week's improvement",
    title="Improving 12-lead ECG forecasts",
    say=(
        "This talk covers only this week's work: a longer-horizon pilot, full-data training "
        "for the 7-second to 2.9-second task at 100 and 50 hertz, new models that keep beat "
        "shape, a blended forecast, and a timing-warp trial that did not help. The blend meets "
        "the 0.0988 millivolt MAE target on development data, with better beat shape, but it is "
        "not an independent test."
    ),
    point="Set the scope: this week's experiments only, not the whole study.",
    transition="First, the forecasting window and the metrics.",
    source="This week's follow-up reports, 29–30 November 2026.",
    takeaway="Development result only; no independent test or clinical validation yet.",
    bullets=(
        "Exploratory 6 s → 3.9 s pilot",
        "Full-data 7 s → 2.9 s training at 100 and 50 Hz",
        "Shape-preserving variants, blend and timing warp",
    ),
    side_title="This week",
    side_text="29–30 Nov 2026\n6 experiments\n12-model blend",
)

KEEP = [
    "What do we forecast?",
    "Why a lower MAE can hide a weakness",
    "Four ways to evaluate a forecast",
    "The causal sn4-gated CNN-LSTM",
    "Exploratory 6 s → 3.9 s pilot",
    "Pilot findings and fair comparison",
    "Training the 7 s → 2.9 s models",
    "100 Hz versus 50 Hz",
    "See the waveform weakness",
    "Minimum gate and no-gate variants",
    "How the blend was selected",
    "Development results: a real trade-off",
    "All 12 leads: lower-error example",
    "All 12 leads: median-error example",
    "All 12 leads: higher-error example",
    "What the confidence intervals say",
    "A learned timing warp did not help",
    "What we cannot claim",
    "What to do next",
]

conclusion = replace(
    by_title["Three things to remember"],
    say=(
        "Three conclusions. First, the full-data gated model had low MAE but smoothed the "
        "heartbeats. Second, the 90/10 blend improved beat shape and timing and stayed just "
        "under the 0.0988 millivolt target on development fold 9. Third, the margin is tiny "
        "and fold 9 is not an independent test, so the next step is a frozen evaluation on "
        "new patients."
    ),
    source="This week's follow-up reports.",
    bullets=(
        "Gated model: low MAE but smooth, damped beats",
        "Blend: better shape/timing, MAE 0.0981 (target 0.0988)",
        "Next: freeze and test on genuinely new patients",
    ),
)

deck.SLIDES = [title, *(by_title[t] for t in KEEP), conclusion]
deck.HERE = HERE

_build_guide = deck.build_guide


def build_guide():
    _build_guide()
    guide = HERE / "PRESENTER_GUIDE.md"
    text = guide.read_text(encoding="utf-8")
    text = text.replace(
        "# Presenter guide: the complete ECG forecasting study",
        "# Presenter guide: this week's ECG forecasting improvements",
    ).replace("Allow about 35–45 minutes", "Allow about 20–25 minutes")
    text = text.replace("for a 15–20 minute overview", "for a 10–15 minute overview").replace(
        "Use the full report when the audience wants every phase and quantitative detail.",
        "Use [REPORT.pdf](REPORT.pdf) for full numbers and settings.",
    )
    text = text.replace(
        "3. Keep the original one-time fold-10 test separate from the newer fold-9 development blend.",
        "3. Say clearly that all numbers come from development fold 9, not an independent test.",
    )
    guide.write_text(text, encoding="utf-8")


deck.build_guide = build_guide

if __name__ == "__main__":
    deck.main()
