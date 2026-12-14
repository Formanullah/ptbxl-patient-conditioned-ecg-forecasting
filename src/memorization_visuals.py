"""Plot a nearest-training-waveform diagnostic for the saved Blend forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.ecg_loader import FS, LEADS, load_split
from src.forecaster import forecast
from src.memorization import TARGET_STEP, centred, nearest, record_mae


def training_neighbor(query, reference):
    """Retrieve at 50 Hz and score at the original 100 Hz."""
    index = nearest(query[:, ::TARGET_STEP], reference[:, ::TARGET_STEP])
    return index, record_mae(query, reference[index])


def plot_multilead(cfg):
    """Reuse saved matches and compare three leads in four distinct validation patients."""
    out = cfg.outputs_dir / "model_comparison" / "memorization"
    scores = pd.read_csv(out / "per_record.csv")
    representatives = scores.sort_values("ecg_id").drop_duplicates("patient_id")
    ranked = representatives.sort_values(["blend_neighbor_mae_mV", "ecg_id"])
    if len(ranked) < 4:
        raise ValueError("This figure needs at least four distinct validation patients.")
    labels = ["Closest", "25th percentile", "Median", "90th percentile"]
    positions = [int(q * (len(ranked) - 1)) for q in (0, 0.25, 0.5, 0.9)]
    selected = ranked.iloc[positions].assign(selection=labels)

    train = load_split(cfg.data.prepared_dir, "train")
    val = load_split(cfg.data.prepared_dir, "val")
    if set(train.meta.patient_id) & set(val.meta.patient_id):
        raise ValueError("Training and validation patients overlap.")
    val_rows = pd.Index(val.meta.ecg_id).get_indexer(selected.ecg_id)
    train_rows = pd.Index(train.meta.ecg_id).get_indexer(selected.blend_neighbor_train_ecg_id)
    if (val_rows < 0).any() or (train_rows < 0).any():
        raise ValueError("A saved match is absent from the prepared dataset.")
    subset = val.subset(val_rows)
    np.testing.assert_array_equal(subset.meta.patient_id, selected.patient_id)
    forecasts, _ = forecast(cfg, "blend", subset)
    actual, blend, reference = (
        centred(subset.target),
        centred(forecasts),
        centred(train.target[train_rows]),
    )
    np.testing.assert_allclose(
        record_mae(blend, reference),
        selected.blend_neighbor_mae_mV,
        atol=1e-6,
        rtol=1e-5,
    )

    leads = ("II", "V2", "V6")
    times = (np.arange(blend.shape[1]) + val.history.shape[1]) / FS
    traces = (
        (actual, "Actual future", "#373737", "-"),
        (blend, "Blend forecast", "#1a6592", "-"),
        (reference, "Closest training future to Blend", "#a55819", "--"),
    )
    fig = plt.figure(figsize=(12, 9.5), layout="constrained")
    fig.suptitle("Blend versus its closest training waveforms across four patients", weight="bold")
    header, *patient_panels = fig.subfigures(5, 1, height_ratios=(0.26, 1, 1, 1, 1))
    legend_ax = header.subplots()
    legend_ax.set_axis_off()
    for row, (subfig, info) in enumerate(zip(patient_panels, selected.itertuples(), strict=True)):
        axes = subfig.subplots(1, len(leads), sharex=True)
        subfig.suptitle(
            f"{info.selection} match   ·   Validation ECG {info.ecg_id}"
            f"   ·   Training ECG {info.blend_neighbor_train_ecg_id}",
            fontsize=11,
        )
        for ax, lead in zip(axes, leads, strict=True):
            ax.set_title(f"Lead {lead}", loc="left", fontsize=9)
            for waves, label, colour, style in traces:
                ax.plot(
                    times,
                    waves[row, :, LEADS.index(lead)],
                    label=label,
                    color=colour,
                    ls=style,
                    lw=1.2,
                )
            ax.set_xlim(times[0], times[-1])
            ax.grid(alpha=0.15)
            ax.tick_params(labelbottom=row == len(selected) - 1, labelsize=8)
        axes[0].set_ylabel("Centered mV")
        if row == 0:
            legend_ax.legend(
                *axes[0].get_legend_handles_labels(),
                loc="center",
                ncol=3,
                frameon=False,
                fontsize=9,
            )
        if row == len(selected) - 1:
            subfig.supxlabel("Time in validation ECG (s)", fontsize=10)
    fig.savefig(out / "nearest_training_multilead.png", dpi=220)
    plt.close(fig)
    selected.to_csv(out / "multilead_examples.csv", index=False)
    print(out / "nearest_training_multilead.png")


def plot(cfg):
    train = load_split(cfg.data.prepared_dir, "train")
    val = load_split(cfg.data.prepared_dir, "val")
    if set(train.meta.patient_id) & set(val.meta.patient_id):
        raise ValueError("Training and validation patients overlap.")
    prediction, _ = forecast(cfg, "blend", val)
    reference = centred(train.target)
    blend = centred(prediction)
    actual = centred(val.target)
    blend_row, blend_distance = training_neighbor(blend, reference)
    _, actual_distance = training_neighbor(actual, reference)
    _, baseline_distance = training_neighbor(centred(val.sn4), reference)

    order = np.argsort(blend_distance, kind="stable")
    cases = [order[0], order[len(order) // 2]]
    if val.meta.iloc[cases[0]].patient_id == val.meta.iloc[cases[1]].patient_id:
        patient = val.meta.iloc[cases[0]].patient_id
        eligible = order[val.meta.iloc[order].patient_id.to_numpy() != patient]
        cases[1] = eligible[len(eligible) // 2]
    selected = val.meta.iloc[cases][["ecg_id", "patient_id"]].copy()
    selected["selection"] = ["closest training match", "median-distance example"]
    selected["nearest_train_ecg_id"] = train.meta.iloc[blend_row[cases]].ecg_id.to_numpy()
    selected["distance_to_training_mV"] = blend_distance[cases]

    fig, grid = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    top = max(actual_distance.max(), blend_distance.max(), baseline_distance.max()) * 1.03
    for ax, d, label, colour in zip(
        grid[0],
        [blend_distance, baseline_distance],
        ["Blend", "sn4"],
        ["#205f8b", "#ae6628"],
        strict=True,
    ):
        ax.scatter(actual_distance, d, s=6, alpha=0.25, color=colour, linewidths=0)
        ax.plot([0, top], [0, top], color="0.4", linestyle=":", label="Equal distance")
        ax.set(
            title=f"{label} vs. actual future",
            xlabel="Actual future → closest training ECG (mV)",
            ylabel=f"{label} → closest training ECG (mV)",
            xlim=(0, top),
            ylim=(0, top),
            aspect="equal",
        )
        ax.legend(frameon=False, loc="upper left")

    j = LEADS.index("II")
    times = (np.arange(blend.shape[1]) + val.history.shape[1]) / FS
    for ax, row, info in zip(grid[1], cases, selected.itertuples(), strict=True):
        ax.plot(times, actual[row, :, j], color="0.15", lw=1.1, label="Actual future")
        ax.plot(times, blend[row, :, j], color="#205f8b", lw=1.4, label="Blend")
        ax.plot(
            times,
            reference[blend_row[row], :, j],
            color="#ae6628",
            lw=1.1,
            linestyle="--",
            label="Closest training future to Blend",
        )
        ax.set(
            title=f"Validation ECG {info.ecg_id} · training ECG {info.nearest_train_ecg_id}",
            xlabel="Time in recording (s)",
            ylabel="Centered lead II (mV)",
        )
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Do Blend forecasts reproduce training ECGs?", weight="bold")

    out = cfg.outputs_dir / "model_comparison" / "memorization"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "nearest_training_waveforms.png", dpi=220)
    plt.close(fig)
    selected.to_csv(out / "overlay_examples.csv", index=False)
    val.meta.assign(
        blend_neighbor_mae_mV=blend_distance,
        actual_neighbor_mae_mV=actual_distance,
        sn4_neighbor_mae_mV=baseline_distance,
        blend_neighbor_train_ecg_id=train.meta.iloc[blend_row].ecg_id.to_numpy(),
    ).to_csv(out / "per_record.csv", index=False)
    print(f"Compared {len(val)} validation ECGs with {len(train)} training ECGs")
    print(
        f"Mean distances (mV): Blend {blend_distance.mean():.5f}, "
        f"actual {actual_distance.mean():.5f}, sn4 {baseline_distance.mean():.5f}"
    )
    print(selected.to_string(index=False))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--multilead", action="store_true", help="Plot saved nearest matches")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.multilead:
        plot_multilead(cfg)
    else:
        plot(cfg)
