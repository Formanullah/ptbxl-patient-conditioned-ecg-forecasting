"""Plot all 12 leads of saved fold-9 forecasts from ``long_horizon_pilot.py --save-predictions``.

    uv run --locked python research/plot_forecasts.py results/full_7s_2p9s.predictions.npz \
        --out reports/full_7s_2p9s/figures

Writes one 12-lead figure for each selected record (best decile, median, and worst decile
by the reference model's record MAE, unless ``--ecg-ids`` is given), plus per-lead and
per-time error summaries. All errors are record means in mV on the 100 Hz grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ptbxl_forecast.data import LEADS  # noqa: E402

RATE = 100
COLORS = ("tab:blue", "tab:green", "tab:purple", "tab:red")


def load(path):
    data = np.load(path)
    models = {
        key.removeprefix("pred_").replace("hz_h", " Hz, hidden ").replace("_", " "): data[key]
        for key in sorted(data.files)
        if key.startswith("pred_")
    }
    if not models:
        raise ValueError(f"{path} contains no model forecasts")
    return data, models


def select(errors, ecg_ids, quantiles=(0.1, 0.5, 0.9)):
    order = np.argsort(errors)
    picks = [order[int(round(q * (len(order) - 1)))] for q in quantiles]
    names = [f"q{int(q * 100):02d}" for q in quantiles]
    return [(name, int(i), int(ecg_ids[i])) for name, i in zip(names, picks, strict=True)]


def plot_record(data, models, i, title, path, context_s=3.0):
    hist, target, sn4 = data["history"][i], data["target"][i], data["sn4"][i]
    h, f = len(hist), len(target)
    shown = min(h, int(context_s * RATE))
    t_hist = np.arange(h - shown, h) / RATE
    t_fut = np.arange(h, h + f) / RATE
    fig, axes = plt.subplots(6, 2, figsize=(16, 18), sharex=True)
    for lead, ax in enumerate(axes.T.ravel()):
        ax.plot(t_hist, hist[-shown:, lead], color="0.45", lw=1, label="observed history")
        ax.plot(t_fut, target[:, lead], color="black", lw=1.3, label="true future")
        ax.plot(t_fut, sn4[:, lead], color="tab:orange", lw=1, ls="--", label="sn4 baseline")
        for color, (name, pred) in zip(COLORS, models.items(), strict=False):
            ax.plot(t_fut, pred[i, :, lead], color=color, lw=1.1, label=f"CNN-LSTM {name}")
        ax.axvline(h / RATE, color="0.2", ls=":", lw=1)
        ax.set_ylabel(f"{LEADS[lead]} (mV)")
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.982), ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_summaries(data, models, out):
    target = data["target"]
    candidates = {"sn4": data["sn4"], **{f"CNN-LSTM {k}": v for k, v in models.items()}}
    colors = ("tab:orange", *COLORS)
    width = 0.8 / len(candidates)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for k, (name, pred) in enumerate(candidates.items()):
        per_lead = np.abs(pred - target).mean(axis=(0, 1))
        ax.bar(np.arange(12) + k * width, per_lead, width, label=name, color=colors[k])
    ax.set_xticks(np.arange(12) + 0.4 - width / 2, LEADS)
    ax.set_ylabel("MAE (mV), record mean")
    ax.set_title("Fold-9 forecast error by lead")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
    ax.legend(frameon=False, loc="upper center", ncol=len(candidates))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "mae_by_lead.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    t = (np.arange(target.shape[1]) + 1) / RATE
    for k, (name, pred) in enumerate(candidates.items()):
        ax.plot(t, np.abs(pred - target).mean(axis=(0, 2)), label=name, color=colors[k])
    ax.set_xlabel("time after forecast start (s)")
    ax.set_ylabel("MAE (mV), all leads")
    ax.set_title("Fold-9 forecast error across the horizon")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "mae_over_horizon.png", dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("predictions", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ecg-ids", type=int, nargs="+", help="plot these records instead")
    args = p.parse_args()
    data, models = load(args.predictions)
    args.out.mkdir(parents=True, exist_ok=True)
    ecg_ids = data["ecg_id"]
    reference = next(iter(models.values()))
    errors = np.abs(reference - data["target"]).mean(axis=(1, 2))
    if args.ecg_ids:
        lookup = {int(e): i for i, e in enumerate(ecg_ids)}
        missing = [e for e in args.ecg_ids if e not in lookup]
        if missing:
            p.error(f"ECG IDs not in the predictions: {missing}")
        picks = [("selected", lookup[e], e) for e in args.ecg_ids]
    else:
        picks = select(errors, ecg_ids)
    for name, i, ecg in picks:
        title = (
            f"ECG {ecg} (patient {int(data['patient_id'][i])}) - {name}, "
            f"{next(iter(models))} MAE {errors[i]:.3f} mV"
        )
        plot_record(data, models, i, title, args.out / f"leads12_{name}_ecg{ecg}.png")
        print(f"wrote 12-lead figure for ECG {ecg} ({name})")
    plot_summaries(data, models, args.out)
    print(f"wrote summaries to {args.out}")


if __name__ == "__main__":
    main()
