"""Step 5: check whether a model memorizes training data or generalizes.

    python -m src.memorization --model gated

Four checks on the validation split (patients never seen in training):

1. Generalization gap: MAE on training records vs validation records. A much larger
   validation error means overfitting (memorizing the training patients).
2. Lookup baseline: forecast each validation record by copying the future of the
   training record whose history looks most similar. A model that is no better than
   this lookup behaves like a lookup table rather than a learned forecaster.
3. Copying training ECGs: how close each forecast is to its nearest training future,
   compared with how close the real future is. Forecasts much closer to stored training
   examples than real futures are suggest the model reproduces training examples.
4. Repeating the patient's own recent beats: MAE between forecast and ``sn4``. A low
   value means the forecast mostly repeats this patient's last cycles. That is expected
   for ``gated``/``additive`` and is not memorization of training data.

Similarity uses signals downsampled to 25-50 Hz with each lead's mean removed, so a
different baseline level does not count as a difference. Results are written to
``outputs/val/<model>/memorization.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Support running this file directly from the checkout.
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_CONFIG, load_config
from src.ecg_loader import Split, load_split
from src.evaluate import sample
from src.forecaster import forecast
from src.models import MODEL_NAMES

HISTORY_STEP = 4  # 100 Hz -> 25 Hz for history similarity
TARGET_STEP = 2  # 100 Hz -> 50 Hz for future similarity


def centred(x: np.ndarray) -> np.ndarray:
    """Remove each record's per-lead mean."""
    x = np.asarray(x, dtype=np.float32)
    return x - x.mean(axis=1, keepdims=True)


def nearest(queries: np.ndarray, reference: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Index of the nearest ``reference`` row (Euclidean) for every ``queries`` row."""
    ref = torch.from_numpy(reference.reshape(len(reference), -1))
    found = []
    for start in range(0, len(queries), chunk):
        q = torch.from_numpy(queries[start : start + chunk].reshape(-1, ref.shape[1]))
        found.append(torch.cdist(q, ref).argmin(dim=1).numpy())
    return np.concatenate(found)


def record_mae(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(a) - np.asarray(b)).mean(axis=(1, 2))


def lookup_forecast(train: Split, val: Split) -> np.ndarray:
    """Future of the most similar training history, moved to the validation level."""
    idx = nearest(
        centred(downsample_history(val.history)), centred(downsample_history(train.history))
    )
    train_level = np.asarray(train.history).mean(axis=1, keepdims=True)[idx]
    val_level = np.asarray(val.history).mean(axis=1, keepdims=True)
    return np.asarray(train.target)[idx] - train_level + val_level


def downsample_history(history: np.ndarray) -> np.ndarray:
    """Downsampled copy of the histories, used only for similarity search."""
    return np.asarray(history[:, ::HISTORY_STEP])


def distance_to_training(futures: np.ndarray, train_futures: np.ndarray) -> np.ndarray:
    """MAE (level-removed) from each future to its nearest training future."""
    query, reference = centred(futures), centred(train_futures)
    idx = nearest(query[:, ::TARGET_STEP], reference[:, ::TARGET_STEP])
    return record_mae(query, reference[idx])


def check(cfg, model_name: str, max_train: int | None, max_val: int | None) -> dict:
    train_all = load_split(cfg.data.prepared_dir, "train")
    val = sample(load_split(cfg.data.prepared_dir, "val"), max_val)
    train_eval = sample(train_all, max_val or len(val), seed=1)
    train_ref = sample(train_all, max_train, seed=2)

    pred_val, _ = forecast(cfg, model_name, val)
    pred_train, _ = forecast(cfg, model_name, train_eval)
    mae_val = float(record_mae(pred_val, val.target).mean())
    mae_train = float(record_mae(pred_train, train_eval.target).mean())

    lookup_mae = float(record_mae(lookup_forecast(train_ref, val), val.target).mean())
    sn4_mae = float(record_mae(val.sn4, val.target).mean())

    pred_to_train = distance_to_training(pred_val, train_ref.target)
    true_to_train = distance_to_training(val.target, train_ref.target)
    pred_to_truth = record_mae(centred(pred_val), centred(val.target))

    result = {
        "model": model_name,
        "validation_records": len(val),
        "training_reference_records": len(train_ref),
        "1_generalization": {
            "train_mae": mae_train,
            "val_mae": mae_val,
            "val_over_train": mae_val / mae_train,
        },
        "2_lookup_baseline": {
            "model_val_mae": mae_val,
            "lookup_val_mae": lookup_mae,
            "sn4_val_mae": sn4_mae,
        },
        "3_copying_training_ecgs": {
            "forecast_to_nearest_training_future": float(pred_to_train.mean()),
            "true_future_to_nearest_training_future": float(true_to_train.mean()),
            "share_closer_to_a_training_future_than_to_own_truth": float(
                (pred_to_train < pred_to_truth).mean()
            ),
        },
        "4_repeating_own_beats": {
            "forecast_to_sn4": float(record_mae(pred_val, val.sn4).mean()),
            "true_future_to_sn4": sn4_mae,
        },
    }
    result["curves"] = learning_curve_gaps(cfg, model_name)
    return result


def learning_curve_gaps(cfg, model_name: str) -> list[dict]:
    """Train and validation L1 at each seed's best epoch, from ``history.csv``."""
    if model_name not in MODEL_NAMES:
        return []
    rows = []
    for path in sorted((cfg.experiments_dir / model_name).glob("seed*/history.csv")):
        h = pd.read_csv(path)
        best = h.loc[h.val_l1.idxmin()]
        rows.append(
            {
                "run": path.parent.name,
                "best_epoch": int(best.epoch),
                "epochs_run": len(h),
                "train_l1": float(best.train_l1),
                "val_l1": float(best.val_l1),
            }
        )
    return rows


def interpret(r: dict) -> list[str]:
    """Plain-language reading of the numbers (rough guide, not a statistical test)."""
    g, lk, cp, own = (
        r["1_generalization"],
        r["2_lookup_baseline"],
        r["3_copying_training_ecgs"],
        r["4_repeating_own_beats"],
    )
    lines = []
    gap = g["val_over_train"] - 1
    if gap > 0.15:
        lines.append(f"Overfitting: validation MAE is {gap:.0%} higher than training MAE.")
    else:
        lines.append(f"No strong overfitting: validation MAE is {gap:+.0%} vs training MAE.")
    gain = 1 - lk["model_val_mae"] / lk["lookup_val_mae"]
    lines.append(
        f"The model is {gain:.0%} better than copying the most similar training patient's future."
        if gain > 0
        else "The model is no better than copying a similar training "
        "patient's future: it behaves like a lookup table."
    )
    ratio = cp["forecast_to_nearest_training_future"] / cp["true_future_to_nearest_training_future"]
    lines.append(
        f"Forecasts are {ratio:.2f}x as far from their nearest training future as real futures "
        "are (<< 1 means forecasts resemble stored training examples or a smooth average "
        "of them)."
    )
    lines.append(
        f"Forecast vs this patient's repeated beats (sn4): {own['forecast_to_sn4']:.4f} mV "
        f"(real future: {own['true_future_to_sn4']:.4f} mV). Lower means the model mostly "
        "repeats the patient's own recent beats."
    )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=(*MODEL_NAMES, "blend"))
    parser.add_argument("--max-train", type=int, help="training records searched (default all)")
    parser.add_argument("--max-val", type=int, help="validation records used (default all)")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.set_num_threads(cfg.training.threads)
    result = check(cfg, args.model, args.max_train, args.max_val)
    result["interpretation"] = interpret(result)
    out = cfg.outputs_dir / "val" / args.model
    out.mkdir(parents=True, exist_ok=True)
    (out / "memorization.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "interpretation"}, indent=2))
    print("\nInterpretation:")
    for line in result["interpretation"]:
        print(" -", line)


if __name__ == "__main__":
    main()
