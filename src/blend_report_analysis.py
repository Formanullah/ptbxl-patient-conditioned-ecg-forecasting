"""Reproduce the all-lead forecasts and occlusion maps for the Blend report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator

from src.config import load_config
from src.ecg_loader import FS, LEADS, load_split
from src.explain import MASK_SAMPLES, ensemble, temporal_occlusion, training_lead_mean
from src.forecaster import checkpoints, forecast, load_model
from src.train import pick_device


def save_figure(fig, path):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_forecasts(history, target, prediction, ids, path):
    count = len(ids)
    if count == 1:
        rows, columns, width, height = 4, 3, 10.8, 6.1
    else:
        rows, columns, width, height = len(LEADS), count, 10.8, 11.8
    fig, grid = plt.subplots(
        rows, columns, figsize=(width, height), layout="constrained", sharex=True, squeeze=False
    )
    past = len(history[0])
    past_time = np.arange(past - FS, past) / FS
    future_time = (past + np.arange(target.shape[1])) / FS
    for lead, name in enumerate(LEADS):
        bounds = np.concatenate((history[:, -FS:], target, prediction), axis=1)[:, :, lead]
        margin = max(0.009, (bounds.max() - bounds.min()) * 0.06)
        for case, ecg_id in enumerate(ids):
            ax = grid[lead, case] if count > 1 else grid.flat[lead]
            ax.plot(past_time, history[case, -FS:, lead], color="0.48", lw=0.8, label="Observed")
            ax.plot(future_time, target[case, :, lead], color="0.13", lw=0.9, label="Actual")
            ax.plot(
                future_time,
                prediction[case, :, lead],
                color="#11658d",
                lw=1.1,
                label="Blend",
            )
            ax.axvline(past / FS, color="0.50", ls=":", lw=0.75)
            ax.set(
                xlim=(past_time[0], (past + target.shape[1]) / FS),
                ylim=(bounds.min() - margin, bounds.max() + margin),
                xticks=(6, 7, 8, 9),
            )
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(labelsize=8, length=2)
            ax.grid(alpha=0.18)
            if count == 1:
                ax.set_title(name, loc="left", fontsize=9, weight="bold")
            else:
                if lead == 0:
                    ax.set_title(f"ECG {ecg_id}", fontsize=11, weight="bold")
                if case == 0:
                    ax.set_ylabel(name, rotation=0, labelpad=13, fontsize=9, weight="bold")
    fig.supxlabel("Time in recording (s)", fontsize=10)
    fig.supylabel("Voltage (mV)", fontsize=10)
    handles, labels = grid.flat[0].get_legend_handles_labels()
    title = f"Validation ECG {ids[0]}" if count == 1 else None
    legend = fig.legend(
        handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=9, title=title
    )
    legend.get_title().set_weight("bold")
    save_figure(fig, path)


def plot_occlusion(matrices, ids, path):
    fig, grid = plt.subplots(
        2,
        2,
        figsize=(9.2, 5.2),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    vmax = float(matrices.max())
    duration = matrices.shape[-1] * MASK_SAMPLES / FS
    for ax, matrix, ecg_id in zip(grid.flat, matrices, ids, strict=True):
        render = ax.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            cmap="cividis",
            vmin=0,
            vmax=vmax,
            extent=(0, duration, len(LEADS) - 0.5, -0.5),
        )
        ax.set(title=f"ECG {ecg_id}", yticks=np.arange(len(LEADS)), yticklabels=LEADS)
        ax.tick_params(labelsize=8)
    fig.supxlabel("Masked interval in observed history (s)")
    fig.supylabel("Input lead")
    fig.colorbar(render, ax=grid, label="Mean absolute forecast change (mV)", shrink=0.9)
    save_figure(fig, path)


def run(cfg):
    root = cfg.outputs_dir / "model_comparison"
    out = root / "ieee_blend"
    out.mkdir(parents=True, exist_ok=True)
    selected = pd.read_csv(root / "memorization" / "multilead_examples.csv")
    ids = selected.ecg_id.to_numpy()
    if len(selected) != 4 or not selected.patient_id.is_unique:
        raise ValueError("The report requires the four previously selected distinct patients.")
    train = load_split(cfg.data.prepared_dir, "train")
    val = load_split(cfg.data.prepared_dir, "val")
    if set(val.meta.fold) != set(cfg.data.val_folds):
        raise ValueError("Prepared validation folds differ from the configuration.")
    if set(train.meta.patient_id) & set(val.meta.patient_id):
        raise ValueError("Training and validation patients overlap.")
    rows = pd.Index(val.meta.ecg_id).get_indexer(ids)
    if (rows < 0).any():
        raise ValueError("A selected ECG is absent from the prepared validation split.")
    cases = val.subset(rows)
    np.testing.assert_array_equal(cases.meta.patient_id, selected.patient_id)
    prediction, _ = forecast(cfg, "blend", cases)
    saved = pd.read_csv(cfg.outputs_dir / "val" / "blend" / "per_record.csv").set_index("ecg_id")
    mae = np.abs(prediction - cases.target).mean(axis=(1, 2))
    np.testing.assert_allclose(mae, saved.loc[ids, "mae"], atol=1e-6, rtol=1e-5)
    plot_forecasts(cases.history, cases.target, prediction, ids, out / "blend_four_patients")
    for index, ecg_id in enumerate(ids):
        case = slice(index, index + 1)
        plot_forecasts(
            cases.history[case],
            cases.target[case],
            prediction[case],
            ids[case],
            out / f"blend_ecg{ecg_id}",
        )

    device = pick_device(cfg.training.device)
    paths = {name: checkpoints(cfg, name) for name in cfg.blend}
    components = {
        name: [load_model(p).to(device) for p in members] for name, members in paths.items()
    }

    def blend(history, sn4):
        return sum(
            weight * ensemble(components[name], history, sn4) for name, weight in cfg.blend.items()
        )

    lead_mean = torch.as_tensor(
        training_lead_mean(train.history), dtype=torch.float32, device=device
    )
    matrices, stats = [], []
    for row, ecg_id in enumerate(ids):
        history, baseline, target = (
            torch.as_tensor(np.array(values[row]), device=device)
            for values in (cases.history, cases.sn4, cases.target)
        )
        original, change, delta = temporal_occlusion(
            [blend], history, baseline, target, lead_mean, 64, rebuild_sn4=True
        )
        np.testing.assert_allclose(original, prediction[row], atol=1e-6, rtol=1e-5)
        max_lead, interval = np.unravel_index(change.argmax(), change.shape)
        window_seconds = MASK_SAMPLES / FS
        final_windows = FS // MASK_SAMPLES
        matrices.append(change)
        stats.append(
            {
                "ecg_id": int(ecg_id),
                "record_mae_mV": float(mae[row]),
                "peak_lead": LEADS[max_lead],
                "start_s": round(interval * window_seconds, 3),
                "end_s": round((interval + 1) * window_seconds, 3),
                "peak_change_mV": float(change[max_lead, interval]),
                "mean_change_mV": float(change.mean()),
                "peak_mask_delta_mae_mV": float(delta[max_lead, interval]),
                "final_second_fraction": float(change[:, -final_windows:].sum() / change.sum()),
            }
        )
        np.savez_compressed(
            out / f"blend_ecg{ecg_id}_occlusion.npz",
            sensitivity_mV=change,
            delta_mae_mV=delta,
            leads=np.array(LEADS),
            start_s=np.arange(change.shape[1]) * window_seconds,
        )
        print(stats[-1], flush=True)
    pd.DataFrame(stats).to_csv(out / "occlusion_metrics.csv", index=False)
    plot_occlusion(np.stack(matrices), ids, out / "blend_four_patients_occlusion")
    manifest = {
        "ecg_ids": ids.tolist(),
        "selection_csv": str(root / "memorization" / "multilead_examples.csv"),
        "validation_folds": list(cfg.data.val_folds),
        "history_samples": cfg.data.history,
        "forecast_samples": cfg.data.horizon,
        "sample_rate_hz": FS,
        "mask_samples": MASK_SAMPLES,
        "masks_per_record": len(LEADS) * (cfg.data.history // MASK_SAMPLES),
        "recompute_sn4": True,
        "blend_weights": cfg.blend,
        "checkpoint_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for members in paths.values()
            for p in members
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(load_config(parser.parse_args().config))
