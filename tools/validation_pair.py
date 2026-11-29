"""Compare saved fold-9 forecasts or measure recurrence of the ECG 553 pilot pattern."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from explain_forecast_pair import occlude
from filelock import FileLock

from config import LEADS, digest, file_hash, load_config, read_json, study_dir
from data import prepare
from evaluate import evaluation_model, verify_evaluation
from preprocessing import inverse_scale

# Pre-specified from the two-epoch pilot, in samples at 100 Hz.
REFERENCE_START = {"cnn_lstm": 690, "fusion_tft": 20}
WIDTH = 10


def compare(root, runs):
    tables, summaries = {}, []
    for model, run in zip(REFERENCE_START, runs, strict=True):
        path = root / "metrics" / run
        verify_evaluation(path, "val")
        scores = read_json(path / "val.json")
        if (scores["architecture"], scores["preprocessing"], scores["feature_set"]) != (
            model,
            "P0",
            "F0",
        ):
            raise ValueError("Expected the raw ECG-only CNN-LSTM and full TFT, in that order")
        if scores["checkpoint_sha256"] != file_hash(root / "checkpoints" / run / "best.pt"):
            raise ValueError("Re-evaluate the current best checkpoint")
        tables[model] = pd.read_csv(path / "val_leads.csv").set_index("lead")[["mae_mV", "rmse_mV"]]
        summaries.append(scores)
    for key in ("cohort", "protocol", "target_sha256", "patients", "records"):
        if summaries[0][key] != summaries[1][key]:
            raise ValueError(f"Validation runs differ on {key}")
    overall = pd.DataFrame(summaries).set_index("architecture")[
        ["patients", "records", "best_epoch", "patient_macro_mae_mV", "rmse_mV"]
    ]
    leads = pd.concat(tables, axis=1).loc[LEADS]
    leads.columns = ["_".join(col) for col in leads.columns]
    for metric in ("mae_mV", "rmse_mV"):
        leads[f"tft_minus_cnn_lstm_{metric}"] = (
            leads[f"fusion_tft_{metric}"] - leads[f"cnn_lstm_{metric}"]
        )
    return overall, leads, summaries


@torch.inference_mode()
def patient_peaks(cfg, cache, root, run, scores, out):
    model, ds, device, scaler, _, _ = evaluation_model(cfg, cache, root / "checkpoints" / run)
    model.eval()
    arch = scores["architecture"]
    metadata = ds.metadata
    with np.load(root / "metrics" / run / "val_predictions.npz") as saved:
        np.testing.assert_array_equal(saved["ecg_id"], metadata.ecg_id)
        np.testing.assert_array_equal(saved["patient_id"], metadata.patient_id)
        predictions = saved["prediction"]
        np.testing.assert_array_equal(saved["target"], ds.waves[:, ds.history :])
    if ds.history != 700 or cfg["data"]["sampling_rate"] != 100:
        raise ValueError("The pilot reference requires 700 history samples at 100 Hz")
    # Include the checkpoint and mask implementation in the restart identity.
    key = digest(
        [
            scores["cohort"],
            scores["checkpoint_sha256"],
            WIDTH,
            file_hash(Path(__file__)),
            file_hash(Path(__file__).with_name("explain_forecast_pair.py")),
        ]
    )
    records = out / "record_maps" / arch / key
    records.mkdir(parents=True, exist_ok=True)
    std = np.asarray(scaler["std"])
    starts = np.arange(0, ds.history, WIDTH)
    peaks = []
    for patient, group in metadata.groupby("patient_id", sort=False):
        maps = []
        for row in group.index:
            ecg_id = int(metadata.at[row, "ecg_id"])
            path = records / f"{ecg_id}.npz"
            if not path.exists():
                x = ds[row]["x"].to(device)
                predicted = model(x[None])
                forecast = inverse_scale(predicted[0].cpu().numpy(), scaler)
                np.testing.assert_allclose(forecast, predictions[row], atol=1e-5, rtol=1e-5)
                frame = occlude(
                    model,
                    x,
                    predicted,
                    std,
                    ds.waves[row, ds.history :],
                    forecast,
                    WIDTH,
                    cfg["training"]["batch_size"],
                )
                arrays = {
                    col: frame.pivot(index="lead", columns="start_sample", values=col)
                    .loc[LEADS, starts]
                    .to_numpy()
                    for col in ("forecast_change_mV", "delta_mae_mV")
                }
                if not all(np.isfinite(a).all() for a in arrays.values()):
                    raise ValueError(f"Nonfinite occlusion score for ECG {ecg_id}")
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, leads=LEADS, start_sample=starts, **arrays)
                tmp.replace(path)
            with np.load(path) as saved:
                maps.append(saved["forecast_change_mV"])
        avg = np.mean(maps, axis=0)
        lead_idx, time_idx = np.where(avg == avg.max())
        # A tie across windows cannot establish one strongest time.
        unique_time = len(set(time_idx)) == 1
        unique_lead = len(set(lead_idx)) == 1
        t = int(starts[time_idx[0]]) if unique_time else None
        lead = LEADS[lead_idx[0]] if unique_lead else None
        peaks.append(
            dict(
                patient_id=int(patient),
                model=arch,
                ecgs=len(group),
                peak_start_sample=t,
                peak_lead=lead,
                peak_change_mV=avg.max(),
                timing_match=t == REFERENCE_START[arch],
                timing_and_aVR_match=t == REFERENCE_START[arch] and lead == "aVR",
            )
        )
        if len(peaks) % 25 == 0:
            print(f"{arch}: {len(peaks)} patients complete", flush=True)
    return pd.DataFrame(peaks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["compare", "occlude"])
    parser.add_argument("--config", default="configs/cnn_lstm_tft.yaml")
    parser.add_argument("--mode", choices=["pilot", "medium"], default="medium")
    parser.add_argument("--runs", required=True, nargs=2, metavar=("CNN_LSTM", "FUSION_TFT"))
    args = parser.parse_args()
    cfg = load_config(args.config, args.mode)
    root = study_dir(cfg) / args.mode
    out = root / "comparison" / "__".join(args.runs)
    out.mkdir(parents=True, exist_ok=True)
    overall, leads, summaries = compare(root, args.runs)
    if args.stage == "compare":
        for name, table in [("overall", overall), ("by_lead", leads)]:
            table.to_csv(out / f"{name}.csv")
            print(table.to_string())
    else:
        torch.set_num_threads(cfg["training"]["threads"])
        cache, manifest = prepare(cfg)
        if manifest["cohort"] != summaries[0]["cohort"]:
            raise ValueError("Cohort differs from the saved validation results")
        meta = pd.read_csv(cache / "metadata_val.csv")
        reference_patient = int(meta.loc[meta.ecg_id == 553, "patient_id"].item())
        with FileLock(str(out / ".occlusion.lock"), timeout=0):
            peaks = pd.concat(
                [
                    patient_peaks(cfg, cache, root, run, scores, out)
                    for run, scores in zip(args.runs, summaries, strict=True)
                ]
            )
            peaks.to_csv(out / "patient_peaks.csv", index=False)
            others = peaks.loc[peaks.patient_id != reference_patient]
            rows = []
            for col in ("timing_match", "timing_and_aVR_match"):
                matches = others.pivot(index="patient_id", columns="model", values=col)
                matches["both_models"] = matches.all(axis=1)
                for model in matches:
                    rows.append(
                        dict(
                            criterion=col,
                            model=model,
                            matches=int(matches[model].sum()),
                            other_patients=len(matches),
                            percent=100 * matches[model].mean(),
                        )
                    )
            recurrence = pd.DataFrame(rows)
            recurrence.to_csv(out / "recurrence.csv", index=False)
            print(recurrence.to_string(index=False))
    print(out)


if __name__ == "__main__":
    main()
