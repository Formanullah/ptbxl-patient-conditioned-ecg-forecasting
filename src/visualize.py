"""Step 4: plot all 12 leads of forecasts against the truth.

    python -m src.visualize --model blend
    python -m src.visualize --model gated --ecg-ids 5139 19978

Without ``--ecg-ids`` it plots three records at the 10th, 50th and 90th percentile of
the model's MAE (good, typical and poor). Figures go to ``outputs/<split>/<model>/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

# Support running this file directly from the checkout.
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_CONFIG, load_config
from src.ecg_loader import FS, LEADS, load_split
from src.forecaster import FORECASTS, forecast

SHOWN_HISTORY = 100  # samples of history drawn before the forecast (1 s)


def plot_record(
    history: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    sn4: np.ndarray | None,
    title: str,
    path: Path,
) -> None:
    n_hist = len(history)
    t_hist = np.arange(n_hist - SHOWN_HISTORY, n_hist) / FS
    t_future = np.arange(n_hist, n_hist + len(target)) / FS
    fig = Figure(figsize=(16, 10))
    axes = fig.subplots(4, 3, sharex=True)
    for lead, ax in enumerate(axes.T.flat):
        ax.plot(t_hist, history[-SHOWN_HISTORY:, lead], color="0.6", lw=1, label="history")
        ax.plot(t_future, target[:, lead], color="black", lw=1.2, label="true future")
        if sn4 is not None:
            ax.plot(t_future, sn4[:, lead], color="tab:orange", lw=0.9, alpha=0.7, label="sn4")
        ax.plot(t_future, prediction[:, lead], color="tab:blue", lw=1.3, ls="--", label="forecast")
        ax.axvline(n_hist / FS, color="tab:red", ls=":", lw=1)
        ax.set_title(LEADS[lead], loc="left", fontweight="bold")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.supxlabel("time (s); forecast starts at the red line")
    fig.supylabel("mV (each lead has its own scale)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=FORECASTS)
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--ecg-ids", type=int, nargs="*", help="records to plot")
    parser.add_argument("--with-sn4", action="store_true", help="also draw the sn4 baseline")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_config(args.config)
    split = load_split(cfg.data.prepared_dir, args.split)
    ids = split.meta.ecg_id.to_numpy()
    if args.ecg_ids:
        missing = set(args.ecg_ids) - set(ids)
        if missing:
            raise SystemExit(f"ecg ids not in the {args.split} split: {sorted(missing)}")
        index = np.array([np.flatnonzero(ids == e)[0] for e in args.ecg_ids])
        labels = [""] * len(args.ecg_ids)
    else:
        prediction, _ = forecast(cfg, args.model, split)
        mae = np.abs(prediction - split.target).mean(axis=(1, 2))
        order = np.argsort(mae)
        index = order[[int(q * (len(order) - 1)) for q in (0.1, 0.5, 0.9)]]
        labels = [" (10th percentile MAE)", " (median MAE)", " (90th percentile MAE)"]

    chosen = split.subset(index)
    prediction, _ = forecast(cfg, args.model, chosen)
    out = cfg.outputs_dir / args.split / args.model
    out.mkdir(parents=True, exist_ok=True)
    for i, label in enumerate(labels):
        ecg_id = int(chosen.meta.ecg_id[i])
        mae = float(np.abs(prediction[i] - chosen.target[i]).mean())
        path = out / f"forecast_ecg{ecg_id}.png"
        plot_record(
            chosen.history[i],
            chosen.target[i],
            prediction[i],
            chosen.sn4[i] if args.with_sn4 else None,
            f"{args.model}: ECG {ecg_id}{label}, MAE {mae:.4f} mV",
            path,
        )
        print(f"saved {path}")


if __name__ == "__main__":
    main()
