"""Build clear report figures from the previously saved results and predictions.

Run from the repository root with ``uv run --locked python
reports/all_experiments/build_figures.py``. No model is trained or re-scored.
The saved result files under results/ are required to regenerate these figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from ptbxl_forecast.data import LEADS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
NAVY = "#20324a"
BLUE = "#2465a4"
TEAL = "#008678"
ORANGE = "#d97915"
PURPLE = "#805a9f"
GREY = "#64748b"
LIGHT = "#e8f1f5"


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def task_windows():
    fig, ax = plt.subplots(figsize=(13, 3.2))
    for y, h, label in [(1.15, 7.0, "Main task: 7 s → 2.9 s"), (0.25, 6.0, "Pilot: 6 s → 3.9 s")]:
        ax.text(0, y + 0.58, label, fontsize=15, color=NAVY, weight="bold")
        ax.add_patch(Rectangle((0, y), h, 0.4, color=BLUE))
        ax.add_patch(Rectangle((h, y), 9.9 - h, 0.4, color=TEAL))
        ax.add_patch(Rectangle((9.9, y), 0.1, 0.4, color=ORANGE))
        ax.text(
            h / 2,
            y + 0.2,
            f"{h:g} s observed history",
            ha="center",
            va="center",
            color="white",
            fontsize=13,
            weight="bold",
        )
        ax.text(
            (h + 9.9) / 2,
            y + 0.2,
            f"{9.9 - h:.1f} s forecast",
            ha="center",
            va="center",
            color="white",
            fontsize=12,
            weight="bold",
        )
    ax.set_xlim(0, 10.1)
    ax.set_ylim(-0.15, 2.05)
    ax.set_xticks([0, 6, 7, 9.9], ["0", "6", "7", "9.9"])
    ax.set_xlabel("Time from recording start (seconds)", fontsize=12)
    ax.set_yticks([])
    ax.text(10.03, 1.34, "trim\n9.9–10 s", fontsize=10, color=ORANGE, va="center")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, "task_windows.png")


def model_overview():
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, w, h, text, fill=LIGHT, color=NAVY):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.07,rounding_size=0.12",
                facecolor=fill,
                edgecolor="#b6c9d6",
                linewidth=1.1,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=12,
            color=color,
            weight="bold",
            linespacing=1.3,
        )

    def arrow(a, b):
        ax.add_patch(
            FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, color=GREY, linewidth=1.6)
        )

    box(0.25, 2.05, 2, 1, "7 s of 12-lead\nhistory")
    box(3.0, 3.25, 2.55, 1, "Causal sn4\nrepeat recent cycles")
    box(3.0, 0.8, 2.55, 1, "Causal decomposition\n+ CNN → LSTM")
    box(7.0, 0.8, 2.25, 1, "Learned gate\nand correction")
    box(10.5, 2.05, 2.9, 1, "Forecast\n290 × 12 samples", fill="#d5efe7")
    arrow((2.3, 2.8), (2.95, 3.55))
    arrow((2.3, 2.2), (2.95, 1.3))
    arrow((5.6, 1.3), (6.95, 1.3))
    arrow((5.6, 3.75), (10.45, 2.8))
    arrow((9.3, 1.3), (10.45, 2.25))
    ax.text(7.85, 3.1, "baseline skip path", color=GREY, fontsize=11, ha="center")
    ax.text(
        7.0,
        0.1,
        "Original: gate × sn4 + correction    |    No gate: sn4 + correction",
        color=NAVY,
        fontsize=12,
        ha="center",
    )
    fig.tight_layout(pad=0.4)
    save(fig, "model_overview.png")


def metric_comparison():
    summary = json.loads((ROOT / "results/shape_selection/summary.json").read_text())
    warp = json.loads((ROOT / "results/full_7s_2p9s_warp.json").read_text())
    scores = summary["fold9"]
    rows = [
        ("sn4", scores["sn4"], ORANGE),
        ("Original gated", scores["gated"], BLUE),
        ("Minimum gate 0.5", scores["floor05"], GREY),
        ("Additive (no gate)", scores["additive"], "#4da590"),
        ("Chosen blend", scores["chosen"], TEAL),
        ("Timing warp", warp["runs"][0]["scores"], PURPLE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), sharey=True)
    specs = [
        ("mae", "Pointwise MAE (mV)", 0.14, 4),
        ("template_mae", "Template MAE (mV)", 0.105, 4),
        ("beat_timing_ms", "Beat timing (ms)", 135, 1),
    ]
    for ax, (key, title, xmax, decimals) in zip(axes, specs, strict=True):
        for i, (_, result, color) in enumerate(rows):
            value = result[key]
            ax.barh(i, value, color=color, height=0.66)
            ax.text(value + xmax * 0.015, i, f"{value:.{decimals}f}", va="center", fontsize=11)
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=14, weight="bold", color=NAVY, pad=13)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].axvline(0.0988, color="#b73732", linestyle="--", linewidth=1.4)
    axes[0].set_xlabel("Dashed line: target 0.0988 mV", color="#b73732", fontsize=10)
    fig.suptitle("Development fold 9: lower is better", fontsize=16, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.6)
    save(fig, "metric_comparison.png")


def two_leads(data, index):
    hist = data["history"][index]
    target = data["target"][index]
    original = data["pred_gated"][index]
    improved = data["pred_shape_preserving"][index]
    th = np.arange(600, 700) / 100
    tf = np.arange(700, 990) / 100
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for row, lead in enumerate((1, 7)):
        low = min(
            hist[600:, lead].min(),
            target[:, lead].min(),
            original[:, lead].min(),
            improved[:, lead].min(),
        )
        high = max(
            hist[600:, lead].max(),
            target[:, lead].max(),
            original[:, lead].max(),
            improved[:, lead].max(),
        )
        pad = max(0.05, (high - low) * 0.12)
        for col, (name, forecast, color) in enumerate(
            (("Original gated", original, BLUE), ("Shape-preserving blend", improved, TEAL))
        ):
            ax = axes[row, col]
            ax.plot(th, hist[600:, lead], color="#929ba3", lw=1.3, label="History")
            ax.plot(tf, target[:, lead], color="#1b2633", lw=1.5, label="True future")
            ax.plot(tf, forecast[:, lead], color=color, lw=1.8, ls="--", label="Forecast")
            ax.axvline(7, color="#9d4040", ls=":", lw=1.5)
            ax.set_ylim(low - pad, high + pad)
            ax.set_ylabel(f"Lead {LEADS[lead]} (mV)", fontsize=12)
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(name, fontsize=14, weight="bold")
            if row == 1:
                ax.set_xlabel("Seconds from start of recording", fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.95),
        frameon=False,
        fontsize=11,
    )
    fig.suptitle(
        "Example ECG 5139: black = truth; dashed = forecast", fontsize=16, weight="bold", color=NAVY
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save(fig, "two_lead_comparison.png")


def all_leads(data, index, label, ecg_id):
    hist = data["history"][index]
    target = data["target"][index]
    forecast = data["pred_shape_preserving"][index]
    th, tf = np.arange(600, 700) / 100, np.arange(700, 990) / 100
    fig, axes = plt.subplots(4, 3, figsize=(16, 9.4), sharex=True)
    for lead, ax in enumerate(axes.flat):
        ax.plot(th, hist[600:, lead], color="#929ba3", lw=1.2, label="Observed history")
        ax.plot(tf, target[:, lead], color="#1b2633", lw=1.45, label="True future")
        ax.plot(tf, forecast[:, lead], color=TEAL, lw=1.6, ls="--", label="Chosen forecast")
        ax.axvline(7, color="#9d4040", ls=":", lw=1)
        ax.set_title(LEADS[lead], fontsize=13, weight="bold", loc="left")
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(alpha=0.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    fig.suptitle(
        f"All 12 leads: ECG {ecg_id} ({label} gated-model error example)",
        fontsize=17,
        weight="bold",
        color=NAVY,
    )
    fig.supxlabel("Time from recording start (s); forecast begins at 7 s", fontsize=12, y=0.015)
    fig.supylabel("Voltage (mV); each lead has its own vertical scale", fontsize=12, x=0.01)
    fig.tight_layout(rect=(0.03, 0.04, 1, 0.91))
    save(fig, f"all_leads_{label}.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    task_windows()
    model_overview()
    metric_comparison()
    path = ROOT / "results/shape_selection/predictions.npz"
    with np.load(path) as data:
        for label, ecg_id in (("q10", 19978), ("q50", 5139), ("q90", 15125)):
            found = np.flatnonzero(data["ecg_id"] == ecg_id)
            if len(found) != 1:
                raise ValueError(f"expected exactly one ECG {ecg_id} in {path}, got {len(found)}")
            index = int(found[0])
            if label == "q50":
                two_leads(data, index)
            all_leads(data, index, label, ecg_id)
    print(f"Built report figures in {OUT}")


if __name__ == "__main__":
    main()
