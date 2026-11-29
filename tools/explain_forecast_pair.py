"""Compare two frozen validation forecasts and probe their observed ECG history."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from config import LEADS, load_config, read_json, study_dir
from data import prepare
from evaluate import evaluation_model, verify_evaluation
from preprocessing import inverse_scale


@torch.inference_mode()
def occlude(model, x, predicted, std, truth, original, width, batch_size):
    """Mask one input lead/window per row. Scores cover every future lead and time."""
    raw_error = np.abs(original - truth).mean()
    rows = []
    masks = [(lead, t) for lead in range(len(LEADS)) for t in range(0, len(x), width)]
    for first in range(0, len(masks), batch_size):
        group = masks[first : first + batch_size]
        masked = x.repeat(len(group), 1, 1)
        for i, (lead, t) in enumerate(group):
            previous = x[t - width : t, lead].mean() if t else 0.0
            masked[i, t : t + width, lead] = previous
        delta = (model(masked) - predicted).cpu().numpy() * std
        for (lead, t), change in zip(group, delta, strict=True):
            rows.append(
                {
                    "lead": LEADS[lead],
                    "start_sample": t,
                    "stop_sample": min(t + width, len(x)),
                    "forecast_change_mV": np.abs(change).mean(),
                    "delta_mae_mV": np.abs(original + change - truth).mean() - raw_error,
                }
            )
    return pd.DataFrame(rows)


def draw(out, ecg_id, raw_history, truth, forecasts, maps, fs):
    past = np.arange(len(raw_history)) / fs
    future = (len(raw_history) + np.arange(len(truth))) / fs
    fig, axes = plt.subplots(4, 3, figsize=(13, 9), sharex=True, layout="constrained")
    for j, ax in enumerate(axes.flat):
        ax.plot(past, raw_history[:, j], color="0.55", lw=0.8, label="Observed")
        ax.plot(future, truth[:, j], color="black", lw=0.9, label="Actual")
        for (label, pred), color in zip(forecasts.items(), ["#2b69a0", "#c96416"], strict=True):
            ax.plot(future, pred[:, j], color=color, lw=1, label=label)
        ax.axvline(future[0], ls=":", color="0.5", lw=0.8)
        ax.set_title(LEADS[j], loc="left")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.suptitle(f"Validation ECG {ecg_id} · observed and forecast voltage")
    fig.supxlabel("Time in recording (s)")
    fig.supylabel("Voltage (mV)")
    fig.savefig(out / "forecasts.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    limit = max(frame.forecast_change_mV.max() for frame in maps.values())
    for ax, (label, frame) in zip(axes, maps.items(), strict=True):
        grid = frame.pivot(index="lead", columns="start_sample", values="forecast_change_mV")
        im = ax.imshow(
            grid.loc[LEADS],
            aspect="auto",
            interpolation="nearest",
            extent=(0, len(raw_history) / fs, len(LEADS) - 0.5, -0.5),
            vmin=0,
            vmax=limit,
            cmap="magma",
        )
        ax.set_yticks(range(len(LEADS)), LEADS)
        ax.set_title(label, loc="left")
    fig.colorbar(im, ax=axes, label="Mean absolute forecast change (mV)")
    fig.supxlabel("Masked interval in observed history (s)")
    fig.suptitle(f"Validation ECG {ecg_id} · sensitivity to masking one lead")
    fig.savefig(out / "occlusion.png", dpi=150)
    plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cnn_lstm_tft.yaml")
    parser.add_argument("--mode", choices=["pilot", "medium", "full"], default="pilot")
    parser.add_argument("--runs", nargs=2, required=True, metavar=("CNN_LSTM", "FUSION_TFT"))
    parser.add_argument("--ecg-id", type=int, help="Defaults to the lowest validation ECG ID")
    args = parser.parse_args()
    cfg = load_config(args.config, args.mode)
    torch.set_num_threads(cfg["training"]["threads"])
    cache, _ = prepare(cfg)
    root = study_dir(cfg) / args.mode
    meta = pd.read_csv(cache / "metadata_val.csv")
    ecg_id = int(meta.ecg_id.min()) if args.ecg_id is None else args.ecg_id
    indices = np.flatnonzero(meta.ecg_id == ecg_id)
    if len(indices) != 1:
        parser.error("Select an ECG from the matched validation cohort")
    row = int(indices[0])
    out = root / "explanations" / "__".join(args.runs) / f"ecg_{ecg_id}"
    forecasts, maps = {}, {}
    roles = [("CNN-LSTM", "cnn_lstm"), ("TFT", "fusion_tft")]
    conditions = []
    for name, (_, arch) in zip(args.runs, roles, strict=True):
        run = read_json(root / "checkpoints" / name / "run.json")
        if run["architecture"] != arch or run["feature_set"] != "F0":
            parser.error("Expected an ECG-only CNN-LSTM and full TFT in that order")
        conditions.append(run["preprocessing"])
    if len(set(conditions)) != 1:
        parser.error("Both models must use the same preprocessing")
    for name, (label, arch) in zip(args.runs, roles, strict=True):
        model, ds, device, scaler, _, _ = evaluation_model(cfg, cache, root / "checkpoints" / name)
        model.eval()
        x = ds[row]["x"].to(device)
        truth = ds.waves[row, len(x) :]
        predicted = model(x[None])
        forecast = inverse_scale(predicted[0].cpu().numpy(), scaler)
        metrics = root / "metrics" / name
        verify_evaluation(metrics, "val")
        with np.load(metrics / "val_predictions.npz") as saved:
            np.testing.assert_array_equal(saved["ecg_id"], meta.ecg_id)
            np.testing.assert_array_equal(saved["patient_id"], meta.patient_id)
            np.testing.assert_array_equal(saved["target"][row], truth)
            np.testing.assert_allclose(saved["prediction"][row], forecast, atol=1e-5, rtol=1e-5)
        forecasts[label] = forecast
        maps[label] = occlude(
            model,
            x,
            predicted,
            np.asarray(scaler["std"]),
            truth,
            forecast,
            width=10,
            batch_size=cfg["training"]["batch_size"],
        )
        if arch == "fusion_tft":
            native = model.network_output(x[None])
            weights = pd.DataFrame(native.encoder_variables[0, :, 0].cpu().numpy(), columns=LEADS)
            weights.index.name = "history_sample"
            # Average the unrenormalized history attention over decoder steps and heads.
            weights["mean_history_attention"] = (
                native.encoder_attention[0].mean((0, 1)).cpu().numpy()
            )
    out.mkdir(parents=True, exist_ok=True)
    weights.to_csv(out / "tft_native_weights.csv")
    pd.concat(maps, names=["model", "row"]).droplevel("row").to_csv(out / "occlusion.csv")
    draw(out, ecg_id, ds.waves[row, : len(x)], truth, forecasts, maps, cfg["data"]["sampling_rate"])
    print(out)


if __name__ == "__main__":
    main()
