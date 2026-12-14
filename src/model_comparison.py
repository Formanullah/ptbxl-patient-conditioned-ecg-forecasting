"""Compare four saved ECG forecasters and audit their outputs across leads."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.additive_analysis import SEED, bootstrap_mean, example_records, representatives
from src.config import load_config
from src.ecg_loader import LEADS, load_split
from src.forecaster import forecast
from src.metrics import METRICS
from src.visualize import plot_record

MODELS = ("cnn_lstm", "additive", "gated", "blend")
LEAD_TOLERANCE_MV = 0.001


def lead_pair_checks(prediction, model):
    for left, right in combinations(range(len(LEADS)), 2):
        difference = np.abs(prediction[:, :, left] - prediction[:, :, right])
        maximum = difference.max(axis=1)
        yield {
            "model": model,
            "lead_a": LEADS[left],
            "lead_b": LEADS[right],
            "records": len(prediction),
            "identical_waveforms": int((maximum == 0).sum()),
            "all_samples_within_1uV": int((maximum <= LEAD_TOLERANCE_MV).sum()),
            "minimum_record_mean_difference_mV": float(difference.mean(axis=1).min()),
            "median_record_mean_difference_mV": float(np.median(difference.mean(axis=1))),
        }


def compare(cfg):
    validation = load_split(cfg.data.prepared_dir, "val")
    if set(validation.meta.fold.unique()) != set(cfg.data.val_folds):
        raise ValueError("Prepared validation folds differ from the saved configuration.")
    ids = validation.meta.ecg_id.to_numpy()
    patient = validation.meta.patient_id.to_numpy()
    chosen = example_records(representatives(validation), np.random.default_rng(SEED))
    target = np.asarray(validation.target)
    predictions = {model: forecast(cfg, model, validation)[0] for model in MODELS[:-1]}
    predictions["blend"] = sum(
        weight * predictions[model] for model, weight in cfg.blend.items()
    ).astype(np.float32)
    source = cfg.outputs_dir / "val"
    out = cfg.outputs_dir / "model_comparison"
    plots = out / "blend_all_leads"
    plots.mkdir(parents=True, exist_ok=True)

    scores, lead_scores, pair_checks = {}, {}, []
    for model, prediction in predictions.items():
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError(f"{model} returned an invalid forecast array.")
        saved = pd.read_csv(source / model / "per_record.csv").set_index("ecg_id")
        if not saved.index.is_unique or set(saved.index) != set(ids):
            raise ValueError(f"Saved {model} scores cover different ECGs.")
        error = np.abs(prediction - target).mean(axis=1)
        np.testing.assert_allclose(error.mean(axis=1), saved.loc[ids, "mae"], atol=1e-6, rtol=1e-4)
        scores[model] = saved.loc[ids, list(METRICS)].groupby(patient).mean()
        lead_scores[model] = pd.DataFrame(error, columns=LEADS).groupby(patient).mean().mean()
        pair_checks.extend(lead_pair_checks(prediction, model))

    summary = pd.DataFrame({name: scores[name].mean() for name in MODELS}).T
    summary.rename_axis("model").to_csv(out / "validation_metrics.csv")
    pd.DataFrame(lead_scores).rename_axis("lead").to_csv(out / "per_lead_mae_mV.csv")
    pairs = pd.DataFrame(pair_checks)
    pairs.to_csv(out / "lead_pair_checks.csv", index=False)
    totals = pairs.groupby("model")[
        ["records", "identical_waveforms", "all_samples_within_1uV"]
    ].sum()
    totals.rename(columns={"records": "record_pair_checks"}).to_csv(out / "lead_check_totals.csv")

    rng = np.random.default_rng(SEED)
    contrasts = []
    for reference in ("additive", "gated", "cnn_lstm"):
        for metric in METRICS:
            delta = (scores["blend"][metric] - scores[reference][metric]).dropna().to_numpy()
            low, high = bootstrap_mean(delta, rng)
            contrasts.append(
                {
                    "contrast": f"blend_minus_{reference}",
                    "metric": metric,
                    "paired_patients": len(delta),
                    "mean_difference": delta.mean(),
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    paired = pd.DataFrame(contrasts)
    paired.to_csv(out / "paired_patient_intervals.csv", index=False)

    examples = validation.meta.iloc[chosen][["ecg_id", "patient_id"]].copy()
    blend = predictions["blend"]
    examples["blend_mae_mV"] = np.abs(blend[chosen] - target[chosen]).mean(axis=(1, 2))
    examples.to_csv(out / "plotted_ecgs.csv", index=False)
    for row, example in zip(chosen, examples.itertuples(index=False), strict=True):
        plot_record(
            validation.history[row],
            target[row],
            blend[row],
            sn4=None,
            title=f"Blend forecast · Validation ECG {example.ecg_id} · MAE "
            f"{example.blend_mae_mV:.4f} mV",
            path=plots / f"forecast_ecg{example.ecg_id}.png",
        )

    (out / "manifest.json").write_text(
        json.dumps(
            {
                "records": len(validation),
                "patients": int(validation.meta.patient_id.nunique()),
                "folds": list(cfg.data.val_folds),
                "blend_weights": cfg.blend,
                "waveform_selection_metrics": ["dtw_mae", "template_mae", "beat_timing_ms"],
                "example_seed": SEED,
                "bootstrap_draws": 5000,
                "near_duplicate_max_sample_difference_mV": LEAD_TOLERANCE_MV,
            },
            indent=2,
        )
        + "\n"
    )
    print(summary.to_string())
    print(totals.to_string())
    print(paired.to_string(index=False))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    compare(load_config(parser.parse_args().config))
