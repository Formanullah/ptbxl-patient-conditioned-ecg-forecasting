"""Calibrate and assess prediction bands for saved ECG forecasts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.ecg_loader import FS, LEADS, load_split
from src.forecaster import checkpoints, forecast

MODELS = ("additive", "transformer")


def split_patients(metadata, seed):
    """Choose one ECG per patient, then split patients in half before prediction."""
    representatives = metadata.sort_values("ecg_id").drop_duplicates("patient_id").index.to_numpy()
    shuffled = np.random.default_rng(seed).permutation(representatives)
    midpoint = len(shuffled) // 2
    return np.sort(shuffled[:midpoint]), np.sort(shuffled[midpoint:])


def conformal_quantile(scores, alpha):
    """Return the finite-sample corrected order statistic for each score column."""
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    if not 0 < alpha < 1 or rank > n:
        raise ValueError("The chosen coverage level needs more calibration patients.")
    if not np.isfinite(scores).all():
        raise ValueError("Calibration scores contain nonfinite values.")
    return np.partition(scores, rank - 1, axis=0)[rank - 1]


def calculate_widths(residuals, alpha):
    pointwise = conformal_quantile(residuals, alpha)
    waveform = conformal_quantile(residuals.max(axis=(1, 2)), alpha)
    return pointwise, waveform


def plot_bands(result, history, target, ecg_id, alpha, path):
    lead = LEADS.index("II")
    context = min(len(history), FS)
    past_time = np.arange(len(history) - context, len(history)) / FS
    future_time = (len(history) + np.arange(len(target))) / FS
    fig, grid = plt.subplots(
        len(result),
        1,
        figsize=(9, 2.85 * len(result)),
        sharex=True,
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    grid = grid[:, 0]
    for ax, (model, values) in zip(grid, result.items(), strict=True):
        pred, widths = values
        pred = pred[:, lead]
        half = widths[:, lead]
        ax.fill_between(
            future_time,
            pred - half,
            pred + half,
            color="#b4d7e8",
            label=f"{1 - alpha:.0%} pointwise band",
        )
        ax.plot(past_time, history[-context:, lead], color="0.5", label="Observed")
        ax.plot(future_time, target[:, lead], color="#222222", label="Actual future")
        ax.plot(future_time, pred, color="#1e678e", label="Point forecast")
        ax.axvline(future_time[0], color="0.5", linewidth=0.8, linestyle=":")
        ax.set_title(model, loc="left")
        ax.set_ylabel("Voltage (mV)")
    grid[0].legend(ncol=4, frameon=False, loc="upper right")
    grid[-1].set_xlabel("Time in recording (s)")
    fig.suptitle(f"ECG {ecg_id}, lead II")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run(cfg, cohort, out, *, alpha, seed, exploratory, models=MODELS):
    calibration, evaluation = split_patients(cohort.meta, seed)
    if not len(evaluation) or math.ceil((len(calibration) + 1) * (1 - alpha)) > len(calibration):
        raise ValueError("Too few unique patients for this calibration/evaluation split.")
    rows = np.concatenate((calibration, evaluation))
    subset = cohort.subset(rows)
    n = len(calibration)
    assert subset.meta.patient_id.is_unique
    labels = subset.meta.assign(role=np.repeat(["calibration", "evaluation"], [n, len(evaluation)]))
    out.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out / "patient_split.csv", index=False)

    summary, detail, patient_scores = [], [], []
    example = int(labels.iloc[n:].ecg_id.to_numpy().argmin())
    example_row = n + example
    target = np.asarray(subset.target)
    example_bands, hashes = {}, {}
    for model in models:
        members = cfg.blend if model == "blend" else (model,)
        paths = [path for member in members for path in checkpoints(cfg, member)]
        hashes[model] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        predictions, _ = forecast(cfg, model, subset)
        residuals = np.abs(predictions - target)
        if residuals.shape != target.shape or not np.isfinite(residuals).all():
            raise ValueError(f"{model} returned invalid forecasts.")
        pointwise, waveform = calculate_widths(residuals[:n], alpha)
        pointwise_inside = residuals[n:] <= pointwise
        waveform_inside = (residuals[n:] <= waveform).all(axis=(1, 2))
        summary.append(
            {
                "model": model,
                "nominal_coverage": 1 - alpha,
                "calibration_patients": n,
                "evaluation_patients": len(evaluation),
                "pointwise_coverage": float(pointwise_inside.mean()),
                "pointwise_mean_width_mV": float(2 * pointwise.mean()),
                "whole_waveform_covered": int(waveform_inside.sum()),
                "whole_waveform_coverage": float(waveform_inside.mean()),
                "whole_waveform_width_mV": float(2 * waveform),
            }
        )
        detail.append(
            pd.DataFrame(
                {
                    "model": model,
                    "lead": np.tile(LEADS, target.shape[1]),
                    "horizon_sample": np.repeat(np.arange(target.shape[1]), len(LEADS)),
                    "coverage": pointwise_inside.mean(axis=0).ravel(),
                    "width_mV": (2 * pointwise).ravel(),
                }
            )
        )
        patient_scores.append(
            labels.iloc[n:][["patient_id", "ecg_id"]].assign(
                model=model,
                pointwise_coverage=pointwise_inside.mean(axis=(1, 2)),
                whole_waveform_covered=waveform_inside,
            )
        )
        example_bands[model] = predictions[example_row], pointwise
        np.savez_compressed(
            out / f"{model}_calibrated_widths.npz",
            pointwise_half_width_mV=pointwise,
            whole_waveform_half_width_mV=waveform,
        )

    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.csv", index=False)
    grid = pd.concat(detail, ignore_index=True)
    grid.to_csv(out / "coverage_by_lead_and_horizon.csv", index=False)
    for name in ("lead", "horizon_sample"):
        grid.groupby(["model", name], sort=False)[["coverage", "width_mV"]].mean().to_csv(
            out / f"coverage_by_{name}.csv"
        )
    pd.concat(patient_scores, ignore_index=True).to_csv(
        out / "evaluation_patients.csv", index=False
    )
    ecg_id = int(labels.iloc[example_row].ecg_id)
    plot_bands(
        example_bands,
        subset.history[example_row],
        target[example_row],
        ecg_id,
        alpha,
        out / f"ecg{ecg_id}_prediction_bands.png",
    )
    manifest = {
        "exploratory": exploratory,
        "folds": sorted(int(fold) for fold in cohort.meta.fold.unique()),
        "seed": seed,
        "nominal_coverage": 1 - alpha,
        "representative": "lowest ECG ID per patient",
        "example_ecg_id": ecg_id,
        "checkpoints_sha256": hashes,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--cohort",
        type=Path,
        help="Separate prepared split directory with history.npy, target.npy, sn4.npy and meta.csv",
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=(*MODELS, "blend", "gated"), default=MODELS)
    args = parser.parse_args()
    models = tuple(dict.fromkeys(args.models))
    if not 0 < args.alpha < 1:
        parser.error("--alpha must be between 0 and 1.")
    cfg = load_config(args.config)
    exploratory = args.cohort is None
    directory = args.cohort or (cfg.data.prepared_dir / "val")
    cohort = load_split(directory.parent, directory.name)
    if not exploratory:
        for name in ("train", "val"):
            metadata = pd.read_csv(
                cfg.data.prepared_dir / name / "meta.csv", usecols=["patient_id"]
            )
            if set(metadata.patient_id).intersection(cohort.meta.patient_id):
                parser.error(
                    f"The supplied cohort shares patient IDs with the prepared {name} split."
                )
    label = "exploratory_val" if exploratory else f"cohort_{directory.name}"
    name = f"seed{args.seed}_alpha{args.alpha:g}"
    if models != MODELS:
        name += "_" + "-".join(models)
    out = cfg.outputs_dir / "uq" / label / name
    if exploratory:
        print("Exploratory: the source validation fold was used for checkpoint selection.")
    run(cfg, cohort, out, alpha=args.alpha, seed=args.seed, exploratory=exploratory, models=models)


if __name__ == "__main__":
    main()
