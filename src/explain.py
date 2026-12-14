"""Explain saved validation forecasts with temporal occlusion or native attention."""

from __future__ import annotations

import argparse
from contextlib import ExitStack

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.baselines import sn4 as repeat_four_cycles
from src.config import DEFAULT_CONFIG, load_config
from src.ecg_loader import FS, LEADS, Split, load_split
from src.forecaster import checkpoints, load_model
from src.train import pick_device

MASK_SAMPLES = FS // 10
OCCLUSION_MODELS = ("cnn_lstm", "additive")
ATTENTION_MODELS = ("transformer", "patchtst_independent", "tft_temporal")


def ensemble(models, history, sn4):
    return sum(model(history, sn4) for model in models) / len(models)


def training_lead_mean(history, chunk_size=128):
    """Fit the first-window replacement on observed training samples only."""
    total = np.zeros(len(LEADS), dtype=np.float64)
    for start in range(0, len(history), chunk_size):
        total += history[start : start + chunk_size].sum(axis=(0, 1), dtype=np.float64)
    return total / (history.shape[0] * history.shape[1])


@torch.inference_mode()
def temporal_occlusion(models, history, sn4, target, lead_mean, batch_size, *, rebuild_sn4=False):
    """Return forecast change and signed change in MAE, in mV, for each mask."""
    steps, leads = history.shape
    if steps % MASK_SAMPLES:
        raise ValueError("The history must contain whole 100 ms windows.")
    masks = [(lead, start) for lead in range(leads) for start in range(0, steps, MASK_SAMPLES)]
    if rebuild_sn4:
        original_sn4 = repeat_four_cycles(history.cpu().numpy(), len(target))
        np.testing.assert_allclose(
            original_sn4,
            sn4.cpu().numpy(),
            atol=1e-6,
            rtol=1e-5,
            err_msg="Recomputed sn4 differs from the prepared baseline for the original ECG.",
        )
    original = ensemble(models, history[None], sn4[None])[0]
    original_mae = (original - target).abs().mean()
    changes, errors = [], []
    for first in range(0, len(masks), batch_size):
        group = masks[first : first + batch_size]
        modified = history.repeat(len(group), 1, 1)
        for i, (lead, start) in enumerate(group):
            replacement = (
                history[start - MASK_SAMPLES : start, lead].mean() if start else lead_mean[lead]
            )
            modified[i, start : start + MASK_SAMPLES, lead] = replacement
        baseline = sn4.expand(len(group), -1, -1)
        if rebuild_sn4:
            baseline = sn4.new_tensor(
                np.stack([repeat_four_cycles(x, len(target)) for x in modified.cpu().numpy()])
            )
        forecast = ensemble(models, modified, baseline)
        changes.append((forecast - original).abs().mean(dim=(1, 2)))
        errors.append((forecast - target).abs().mean(dim=(1, 2)) - original_mae)
    shape = (leads, steps // MASK_SAMPLES)
    return (
        original.cpu().numpy(),
        torch.cat(changes).view(shape).cpu().numpy(),
        torch.cat(errors).view(shape).cpu().numpy(),
    )


@torch.inference_mode()
def capture_attention(model, history, sn4, attention_modules):
    """Capture native weights by layer and verify that capture preserves the forecast."""
    original = model(history[None], sn4[None])
    weights = []

    def request_weights(module, args, kwargs):
        return args, {**kwargs, "need_weights": True, "average_attn_weights": False}

    def collect_weights(module, args, result):
        weights.append(result[1].cpu())

    with ExitStack() as cleanup:
        for attn in attention_modules:
            cleanup.callback(
                attn.register_forward_pre_hook(request_weights, with_kwargs=True).remove
            )
            cleanup.callback(attn.register_forward_hook(collect_weights).remove)
        captured_forecast = model(history[None], sn4[None])

    torch.testing.assert_close(captured_forecast, original, rtol=1e-4, atol=1e-5)
    if len(weights) != len(attention_modules):
        raise RuntimeError("The attention hooks did not capture every requested layer.")
    matrix = torch.stack(weights)
    torch.testing.assert_close(matrix.sum(-1), torch.ones_like(matrix[..., 0]))
    return original[0].cpu().numpy(), matrix.numpy()


def transformer_cross_attention(model, history, sn4):
    """Return the normal forecast and decoder weights as [layer, head, future, history]."""
    layers = [layer.multihead_attn for layer in model.transformer.decoder.layers]
    original, matrix = capture_attention(model, history, sn4, layers)
    matrix = matrix[:, 0]
    expected = (
        len(layers),
        layers[0].num_heads,
        model.horizon // model.token,
        len(history) // model.token,
    )
    if tuple(matrix.shape) != expected:
        raise RuntimeError(f"Expected attention shape {expected}, got {tuple(matrix.shape)}.")
    return original, matrix


def encoder_self_attention(model, history, sn4, *, per_lead):
    """Return [layer, item, head, query, key] weights from encoder self-attention."""
    encoder = model.encoder if per_lead else model.attention
    layers = [layer.self_attn for layer in encoder.layers]
    original, matrix = capture_attention(model, history, sn4, layers)
    items = model.input_size if per_lead else 1
    tokens = model.num_patches if per_lead else len(history)
    expected = (len(layers), items, layers[0].num_heads, tokens, tokens)
    if matrix.shape != expected:
        raise RuntimeError(f"Expected attention shape {expected}, got {matrix.shape}.")
    return original, matrix


def save_heatmap(matrix, path, title, *, token, y_axis, colorbar, history_seconds, future_seconds):
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    heat = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        extent=(0, history_seconds, *y_axis),
        vmin=0,
    )
    fig.colorbar(heat, ax=ax, label=colorbar)
    ax.set(title=title, xlabel=f"Observed history (s), {1000 * token / FS:g} ms per column")
    if future_seconds is None:
        ax.set(yticks=np.arange(len(LEADS)), yticklabels=LEADS, ylabel="Masked input lead")
    else:
        ax.set(ylabel="Forecast time in recording (s)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_encoder_heatmap(matrix, starts, path, title, per_lead):
    """Plot final-layer attention between observed patches or samples."""
    fig, grid = plt.subplots(
        3 if per_lead else 1,
        4 if per_lead else 1,
        squeeze=False,
        figsize=(11, 8) if per_lead else (8, 6),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    labels = LEADS if per_lead else ("",)
    step = (starts[1] - starts[0]) if len(starts) > 1 else 1
    bounds = (starts[0] / FS, (starts[-1] + step) / FS)
    for ax, label, values in zip(grid.flat, labels, matrix, strict=True):
        heat = ax.imshow(
            values,
            interpolation="nearest",
            aspect="auto",
            cmap="magma",
            vmin=0,
            vmax=matrix.max(),
            extent=(*bounds, *bounds[::-1]),
        )
        ax.set_title(label)
    fig.supxlabel("History key start (s)")
    fig.supylabel("History query start (s)")
    fig.suptitle(title)
    fig.colorbar(heat, ax=grid, label="Self-attention weight")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def pick_records(split, ecg_ids, n_patients, seed):
    if n_patients is None:
        ids = ecg_ids or [553]
        locations = split.meta.reset_index(drop=True).reset_index().set_index("ecg_id")["index"]
        absent = set(ids) - set(locations.index)
        if absent:
            raise ValueError(f"ECG IDs absent from this validation split: {sorted(absent)}")
        return locations.loc[list(dict.fromkeys(ids))].to_numpy()
    patients = np.sort(split.meta.patient_id.unique())
    chosen = np.random.default_rng(seed).choice(
        patients, size=min(n_patients, len(patients)), replace=False
    )
    return np.flatnonzero(split.meta.patient_id.isin(chosen))


def verify_mae(original, target, ecg_id, scores):
    mae = float(np.abs(original - target).mean())
    if ecg_id in scores.index:
        np.testing.assert_allclose(
            mae,
            scores.loc[ecg_id, "mae"],
            rtol=1e-4,
            atol=1e-6,
            err_msg=f"Replayed forecast MAE differs from saved evaluation of ECG {ecg_id}.",
        )
    return mae


def explain_record(
    name, models, paths, split: Split, row, device, out, lead_mean, batch_size, scores, plot
):
    meta = split.meta.iloc[row]
    ecg_id = int(meta.ecg_id)
    history, sn4, target = (
        torch.tensor(array[row], dtype=torch.float32, device=device)
        for array in (split.history, split.sn4, split.target)
    )
    duration = len(history) / FS
    info = {"ecg_id": ecg_id, "patient_id": int(meta.patient_id)}
    if name in OCCLUSION_MODELS:
        additive = name == "additive"
        original, change, delta_mae = temporal_occlusion(
            models, history, sn4, target, lead_mean, batch_size, rebuild_sn4=additive
        )
        lead, window = np.unravel_index(change.argmax(), change.shape)
        start = window * MASK_SAMPLES
        info.update(
            peak_lead=LEADS[lead],
            peak_start_s=start / FS,
            peak_change_mV=float(change[lead, window]),
            peak_in_final_100ms=bool(
                window == change.shape[1] - 1 and np.count_nonzero(change == change.max()) == 1
            ),
        )
        arrays = dict(
            forecast_change_mV=change,
            delta_mae_mV=delta_mae,
            start_sample=np.arange(change.shape[1]) * MASK_SAMPLES,
            leads=np.array(LEADS),
            recomputed_sn4=additive,
        )
        chart = dict(
            matrix=change,
            token=MASK_SAMPLES,
            y_axis=(len(LEADS) - 0.5, -0.5),
            colorbar="Mean absolute forecast change (mV)",
            future_seconds=None,
        )
        heading = (
            "Additive temporal occlusion (sn4 recomputed)"
            if additive
            else "CNN-LSTM temporal occlusion"
        )
    elif name == "transformer":
        results = [transformer_cross_attention(model, history, sn4) for model in models]
        original = np.mean([result[0] for result in results], axis=0)
        weights = np.stack([result[1] for result in results])
        token = models[0].token
        change = weights[:, -1].mean(axis=(0, 1))
        recent = min(len(history), FS) // token
        if recent:
            info["attention_share_last_second"] = float(change[:, -recent:].sum(1).mean())
        arrays = dict(
            cross_attention=weights,
            final_layer_mean_attention=change,
            history_start_sample=np.arange(change.shape[1]) * token,
            forecast_start_sample=len(history) + np.arange(change.shape[0]) * token,
        )
        future = len(target) / FS
        chart = dict(
            matrix=change,
            token=token,
            y_axis=(duration + future, duration),
            colorbar="Cross-attention weight",
            future_seconds=future,
        )
        heading = "Transformer decoder cross-attention (final layer, mean over heads)"
    else:
        per_lead = name == "patchtst_independent"
        results = [
            encoder_self_attention(model, history, sn4, per_lead=per_lead) for model in models
        ]
        original = np.mean([result[0] for result in results], axis=0)
        weights = np.stack([result[1] for result in results])
        change = weights[:, -1].mean(axis=(0, 2))
        token = models[0].patch_len if per_lead else 1
        stride = models[0].stride if per_lead else 1
        starts = np.arange(change.shape[-1]) * stride
        recent = starts + token / 2 >= len(history) - FS
        info["attention_share_last_second"] = float(change[..., recent].sum(-1).mean())
        arrays = dict(
            self_attention=weights,
            final_layer_mean_attention=change,
            attention_items=np.array(LEADS if per_lead else ["joint_12_leads"]),
            history_start_sample=starts,
            history_stop_sample=starts + token,
        )
        model_label = "PatchTST" if per_lead else "TFT Temporal"
        heading = f"{model_label} encoder self-attention (final layer, mean over heads)"

    actual = target.cpu().numpy()
    info["mae_mV"] = verify_mae(original, actual, ecg_id, scores)
    info["compared_with_saved_mae"] = ecg_id in scores.index
    np.savez_compressed(
        out / f"ecg{ecg_id}.npz",
        **arrays,
        original_forecast_mV=original,
        actual_future_mV=actual,
        checkpoint_paths=np.array([str(path) for path in paths]),
    )
    if plot:
        path = out / f"ecg{ecg_id}.png"
        title = f"Validation ECG {ecg_id} — {heading}"
        if name in ("patchtst_independent", "tft_temporal"):
            save_encoder_heatmap(change, starts, path, title, per_lead)
        else:
            save_heatmap(path=path, title=title, history_seconds=duration, **chart)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--model", required=True, choices=OCCLUSION_MODELS + ATTENTION_MODELS)
    records = parser.add_mutually_exclusive_group()
    records.add_argument("--ecg-ids", nargs="+", type=int)
    records.add_argument("--patients", type=int, help="sample whole validation patients")
    parser.add_argument("--seed", type=int, default=42, help="patient sampling seed")
    args = parser.parse_args()
    if args.patients is not None and args.patients < 1:
        parser.error("--patients must be positive")

    cfg = load_config(args.config)
    device = pick_device(cfg.training.device)
    torch.set_num_threads(cfg.training.threads)
    paths = checkpoints(cfg, args.model)
    models = [load_model(path).to(device) for path in paths]
    split = load_split(cfg.data.prepared_dir, "val")
    selected = pick_records(split, args.ecg_ids, args.patients, args.seed)
    lead_mean = None
    if args.model in OCCLUSION_MODELS:
        train = load_split(cfg.data.prepared_dir, "train")
        lead_mean = torch.tensor(training_lead_mean(train.history), device=device)
    score_path = cfg.outputs_dir / "val" / args.model / "per_record.csv"
    scores = pd.read_csv(score_path).set_index("ecg_id") if score_path.exists() else pd.DataFrame()
    out = cfg.outputs_dir / "explainability" / "val" / args.model
    if args.patients is not None:
        out /= f"patients{args.patients}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in enumerate(selected):
        rows.append(
            explain_record(
                args.model,
                models,
                paths,
                split,
                row,
                device,
                out,
                lead_mean,
                cfg.training.batch_size,
                scores,
                plot=args.patients is None or index == 0,
            )
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "per_record.csv", index=False)
    measure = (
        "peak_in_final_100ms" if args.model in OCCLUSION_MODELS else "attention_share_last_second"
    )
    patients = summary.groupby("patient_id").agg(
        ecgs=("ecg_id", "size"), mean_mae_mV=("mae_mV", "mean")
    )
    patients[measure] = summary.groupby("patient_id")[measure].mean()
    patients.to_csv(out / "per_patient.csv")
    print(f"{args.model}: {len(summary)} ECGs, {len(patients)} patients")
    print(f"Equal-patient mean {measure}: {patients[measure].mean():.4f}")
    print(f"Saved MAE checks: {summary.compared_with_saved_mae.sum()}/{len(summary)}")
    print(out)


if __name__ == "__main__":
    main()
