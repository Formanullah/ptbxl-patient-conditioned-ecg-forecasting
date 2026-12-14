"""Plot Additive forecasts across validation patients and check similarity to training ECGs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.ecg_loader import load_split
from src.forecaster import checkpoints, forecast, load_model
from src.memorization import HISTORY_STEP, TARGET_STEP, centred, nearest, record_mae
from src.train import pick_device
from src.visualize import plot_record

SEED = 42


def representatives(split):
    """Use one ECG per patient, selected by lowest ECG ID."""
    return split.meta.sort_values("ecg_id").drop_duplicates("patient_id").index.to_numpy()


def bootstrap_mean(values, rng):
    """Paired patient bootstrap for a precomputed vector of patient differences."""
    replicates = [rng.choice(values, (500, len(values)), replace=True).mean(1) for _ in range(10)]
    return np.quantile(np.concatenate(replicates), [0.025, 0.975]).tolist()


def verify_corrections(cfg, subset, expected):
    """Check that forecast minus baseline equals the learned head output."""
    device = pick_device(cfg.training.device)
    histories = torch.as_tensor(np.asarray(subset.history), device=device)
    corrections = []
    with torch.inference_mode():
        for path in checkpoints(cfg, "additive"):
            body = load_model(path).to(device).body
            correction = body.head(body.encode(histories)).reshape(expected.shape)
            corrections.append(correction.cpu().numpy())
    np.testing.assert_allclose(np.mean(corrections, axis=0), expected, atol=1e-6, rtol=1e-5)


def example_records(patient_rows, rng):
    return np.sort(rng.choice(patient_rows, min(6, len(patient_rows)), replace=False))


def plot_forecasts(split, predictions, out):
    out.mkdir(parents=True, exist_ok=True)
    for row, meta in enumerate(split.meta.itertuples(index=False)):
        target = split.target[row]
        prediction = predictions[row]
        mae = np.abs(prediction - target).mean()
        plot_record(
            split.history[row],
            target,
            prediction,
            sn4=None,
            title=f"Additive forecast · Validation ECG {meta.ecg_id} · MAE {mae:.4f} mV",
            path=out / f"forecast_ecg{meta.ecg_id}.png",
        )


def plot_checks(patients, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    orders = ["additive", "sn4", "gated", "lookup"]
    names = ["Additive", "sn4", "Gated", "Training lookup"]
    left.barh(
        names,
        [patients[f"{m}_mae_mV"].mean() for m in orders],
        color=["#175c87", "#b76d1c", "#48796a", "#777777"],
    )
    left.invert_yaxis()
    left.set(xlabel="Mean patient MAE (mV)", title="Error against the actual future")
    for bar in left.patches:
        score = bar.get_width()
        left.text(score + 0.002, bar.get_y() + bar.get_height() / 2, f"{score:.3f}", va="center")
    left.set_xlim(right=patients[[f"{m}_mae_mV" for m in orders]].mean().max() + 0.035)

    x = patients.actual_nearest_mV
    y = patients.additive_nearest_mV
    high = max(x.max(), y.max()) * 1.03
    right.plot([0, high], [0, high], color="0.4", ls=":", label="Equal distance")
    right.scatter(x, y, s=7, alpha=0.28, color="#175c87", linewidths=0)
    right.set(
        xlim=(0, high),
        ylim=(0, high),
        aspect="equal",
        xlabel="Actual future distance (mV)",
        ylabel="Additive forecast distance (mV)",
        title="Distance to the nearest training future",
    )
    right.legend(frameon=False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def analyze(cfg, out):
    train = load_split(cfg.data.prepared_dir, "train")
    val = load_split(cfg.data.prepared_dir, "val")
    if set(train.meta.patient_id) & set(val.meta.patient_id):
        raise ValueError("The training and validation patient sets overlap.")
    torch.set_num_threads(cfg.training.threads)
    val_rows = representatives(val)
    train_patients = representatives(train)
    if len(val_rows) < 2 or not len(train_patients):
        raise ValueError("This analysis needs training ECGs and at least two validation patients.")
    rng = np.random.default_rng(SEED)
    example_rows = example_records(val_rows, rng)
    matched_count = min(len(train_patients), len(val_rows))
    train_rows = np.sort(rng.choice(train_patients, matched_count, replace=False))
    sample_train = train.subset(train_rows)

    additive, _ = forecast(cfg, "additive", val)
    gated, _ = forecast(cfg, "gated", val)
    train_prediction, _ = forecast(cfg, "additive", sample_train)
    sn4, target = np.asarray(val.sn4), np.asarray(val.target)
    correction = additive - sn4
    verify_corrections(cfg, val.subset(example_rows), correction[example_rows])

    # Same history-based lookup as the existing memorization check, with neighbor IDs saved.
    lookup_row = nearest(
        centred(val.history[:, ::HISTORY_STEP]), centred(train.history[:, ::HISTORY_STEP])
    )
    train_level = np.asarray(train.history[lookup_row]).mean(axis=1, keepdims=True)
    val_level = np.asarray(val.history).mean(axis=1, keepdims=True)
    lookup = np.asarray(train.target[lookup_row]) - train_level + val_level
    records = val.meta.copy()
    records["lookup_train_ecg_id"] = train.meta.iloc[lookup_row].ecg_id.to_numpy()
    for name, prediction in [
        ("additive", additive),
        ("sn4", sn4),
        ("gated", gated),
        ("lookup", lookup),
    ]:
        records[f"{name}_mae_mV"] = record_mae(prediction, target)
        if name != "lookup":
            path = cfg.outputs_dir / "val" / name / "per_record.csv"
            if path.exists():
                saved = pd.read_csv(path).set_index("ecg_id").reindex(records.ecg_id)
                np.testing.assert_allclose(
                    records[f"{name}_mae_mV"], saved.mae, atol=1e-6, rtol=1e-4
                )

    # Remove each lead's level before selecting a neighbor in downsampled signal space.
    training_futures = centred(train.target)
    for name, wave in [("actual", target), ("additive", additive), ("sn4", sn4)]:
        queries = centred(wave)
        row = nearest(queries[:, ::TARGET_STEP], training_futures[:, ::TARGET_STEP])
        records[f"{name}_nearest_train_ecg_id"] = train.meta.iloc[row].ecg_id.to_numpy()
        records[f"{name}_nearest_mV"] = record_mae(queries, training_futures[row])
    records["additive_to_own_sn4_mV"] = np.abs(correction).mean(axis=(1, 2))
    records["additive_to_truth_centered_mV"] = record_mae(centred(additive), centred(target))
    records["additive_closer_to_training_than_truth"] = (
        records.additive_nearest_mV < records.additive_to_truth_centered_mV
    )

    # Permute learned corrections across distinct patients while retaining each patient's sn4.
    shuffled_rows = rng.permutation(val_rows)
    other_patient = np.roll(shuffled_rows, 1)
    swapped = record_mae(sn4[shuffled_rows] + correction[other_patient], target[shuffled_rows])
    swap_table = records.iloc[shuffled_rows][["ecg_id", "patient_id", "additive_mae_mV"]].copy()
    swap_table["donor_ecg_id"] = records.iloc[other_patient].ecg_id.to_numpy()
    swap_table["swapped_correction_mae_mV"] = swapped
    gap_val_rows = (
        val_rows
        if matched_count == len(val_rows)
        else rng.choice(val_rows, matched_count, replace=False)
    )

    measures = [c for c in records if c.endswith("_mV")]
    patients = records.groupby("patient_id")[measures].mean()
    gaps = {}
    for baseline in ("sn4", "lookup"):
        difference = (patients[f"{baseline}_mae_mV"] - patients.additive_mae_mV).to_numpy()
        gaps[baseline] = {
            "mean_reduction_mV": float(difference.mean()),
            "patient_bootstrap_ci95_mV": bootstrap_mean(difference, rng),
            "fraction_of_patients_with_lower_additive_mae": float((difference > 0).mean()),
        }

    summary = {
        "seed": SEED,
        "training_reference_ecgs": len(train),
        "training_reference_patients": int(train.meta.patient_id.nunique()),
        "validation_ecgs": len(val),
        "validation_patients": len(patients),
        "training_validation_patient_overlap": 0,
        "example_ecg_ids": records.iloc[example_rows].ecg_id.tolist(),
        "patient_macro_mean_mV": patients.mean().to_dict(),
        "paired_patient_improvement_over": gaps,
        "additive_centered_nearest_closer_than_own_truth_record_fraction": float(
            records.additive_closer_to_training_than_truth.mean()
        ),
        "matched_patient_count_per_split": matched_count,
        "additive_matched_train_mae_mV": float(
            record_mae(train_prediction, sample_train.target).mean()
        ),
        "additive_matched_val_mae_mV": float(records.iloc[gap_val_rows].additive_mae_mV.mean()),
        "matched_correction_mae_mV": float(swap_table.additive_mae_mV.mean()),
        "swapped_correction_mae_mV": float(swapped.mean()),
        "correction_used_history_only": True,
    }
    out.mkdir(parents=True, exist_ok=True)
    records.to_csv(out / "per_ecg.csv", index=False)
    patients.to_csv(out / "per_patient.csv")
    swap_table.to_csv(out / "swapped_correction.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_forecasts(val.subset(example_rows), additive[example_rows], out / "all_leads")
    plot_checks(patients, out / "memorization_checks.png")
    print(json.dumps(summary, indent=2))
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--forecasts-only", action="store_true", help="Plot six validation ECGs")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = cfg.outputs_dir / "explainability" / "val" / "additive_components"
    if args.forecasts_only:
        validation = load_split(cfg.data.prepared_dir, "val")
        rows = example_records(representatives(validation), np.random.default_rng(SEED))
        chosen = validation.subset(rows)
        predictions, _ = forecast(cfg, "additive", chosen)
        plot_forecasts(chosen, predictions, out / "all_leads")
        print(out / "all_leads")
    else:
        analyze(cfg, out)


if __name__ == "__main__":
    main()
