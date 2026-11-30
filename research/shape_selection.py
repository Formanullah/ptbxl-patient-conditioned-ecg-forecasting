"""Pick a shape-preserving 7 s -> 2.9 s forecast on the internal holdout, then score it on fold 9.

    uv run --locked python research/shape_selection.py

Candidates are the six-seed ensembles of the runs in ``RUNS`` (trained by
``long_horizon_pilot.py``), and blends ``w * other + (1 - w) * gated`` with the gated
ensemble. The choice uses only the internal holdout patients of folds 1-8:
lowest template MAE among candidates whose holdout MAE is at most ``MAX_MAE - MARGIN``.
Fold 9 is scored once for the chosen candidate and the unblended runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from long_horizon_pilot import SUITE, baseline, baseline_ext, load_checkpoint  # noqa: E402

from ptbxl_forecast import metrics, stats  # noqa: E402
from ptbxl_forecast.config import load_config  # noqa: E402
from ptbxl_forecast.data import load_dataset  # noqa: E402
from ptbxl_forecast.preprocessing import pack_baseline  # noqa: E402
from ptbxl_forecast.splits import patient_holdout  # noqa: E402
from ptbxl_forecast.training import predict  # noqa: E402

H, F = 700, 290
RUNS = {
    "gated": "results/full_7s_2p9s",
    "floor05": "results/full_7s_2p9s_floor05",
    "additive": "results/full_7s_2p9s_additive",
}
MAX_MAE, MARGIN = 0.0988, 0.002  # required fold-9 MAE (mV) and a safety margin
WEIGHTS = np.round(np.arange(0.0, 1.01, 0.1), 2)


def ensemble(prefix, x):
    """Mean forecast of the 100 Hz checkpoints of one run for raw histories ``x``."""
    paths = sorted(Path(prefix + "_checkpoints").glob("*_100hz_h128_s*.pt"))
    if len(paths) != 6:
        raise FileNotFoundError(f"expected 6 checkpoints for {prefix}, found {len(paths)}")
    packed, preds = {}, []
    for path in paths:
        model, pipe = load_checkpoint(path)
        if pipe.pack_len not in packed:  # the warp model reads an extended sn4
            margin = (pipe.pack_len - F) // 2
            base = baseline_ext(x, H, F, margin) if margin else baseline(x, H, F)
            packed[pipe.pack_len] = pack_baseline(x, base, H)
        preds.append(predict(model, pipe, packed[pipe.pack_len]))
    return np.mean(preds, axis=0)


def scorer(x, y, patients, dtw):
    peaks = [metrics.detect_beats(x[i], y[i]) for i in range(len(y))]

    def score(pred):
        rec = metrics.evaluate(x, y, pred, true_peaks=peaks, dtw=dtw)
        return rec, {m: stats.patient_macro(rec[m], patients) for m in SUITE if m in rec}

    return score


def candidates(preds):
    out = {name: pred for name, pred in preds.items()}
    for other in [n for n in preds if n != "gated"]:
        for w in WEIGHTS[1:-1]:
            out[f"{w:.1f}*{other}+{1 - w:.1f}*gated"] = w * preds[other] + (1 - w) * preds["gated"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/shape_selection"))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    meta, sig, _ = load_dataset(load_config(), "dev", cache_dir=".cache/data", workers=1)
    hold = patient_holdout(meta[meta.strat_fold != 9], 0.2, seed=0)["val"]
    ev = meta[meta.strat_fold == 9]
    row = meta.index.get_indexer

    # 1. Selection on the internal holdout (training folds only).
    rec = sig[row(hold.index), : H + F].astype(np.float64)
    xh, yh = rec[:, :H], rec[:, H:]
    print(f"holdout: {len(rec)} records, {hold.patient_id.nunique()} patients", flush=True)
    hold_preds = {name: ensemble(prefix, xh) for name, prefix in RUNS.items()}
    hold_preds["sn4"] = baseline(xh, H, F).astype(np.float64)
    score_h = scorer(xh, yh, hold.patient_id.to_numpy(), dtw=False)
    table = {}
    for name, pred in candidates(hold_preds).items():
        table[name] = score_h(pred)[1]
        print(f"  holdout {name}: {table[name]}", flush=True)
    allowed = {n: s for n, s in table.items() if s["mae"] <= MAX_MAE - MARGIN}
    chosen = min(allowed, key=lambda n: allowed[n]["template_mae"])
    print(f"chosen on holdout: {chosen} {table[chosen]}", flush=True)

    # 2. One evaluation of the chosen candidate (and the unblended runs) on fold 9.
    data = np.load(RUNS["gated"] + ".predictions.npz")
    if not np.array_equal(data["ecg_id"], ev.index.to_numpy()):
        raise ValueError("fold-9 predictions do not match the fold-9 records")
    x, y = data["history"].astype(np.float64), data["target"].astype(np.float64)
    pid = data["patient_id"]
    preds = {"gated": data["pred_100hz_h128"].astype(np.float64)}
    for name in [n for n in RUNS if n != "gated"]:
        other = np.load(RUNS[name] + ".predictions.npz")
        if not np.array_equal(other["ecg_id"], data["ecg_id"]):
            raise ValueError(f"{name} fold-9 records differ")
        preds[name] = other["pred_100hz_h128"].astype(np.float64)
    preds["sn4"] = data["sn4"].astype(np.float64)
    chosen_pred = candidates(preds)[chosen]
    score_t = scorer(x, y, pid, dtw=True)
    records, fold9 = {}, {}
    for name, pred in {**preds, "chosen": chosen_pred}.items():
        records[name], fold9[name] = score_t(pred)
        print(f"  fold 9 {name}: {fold9[name]}", flush=True)
    deltas = {}
    for ref in ("gated", "sn4"):
        for m in ("mae", "template_mae", "beat_timing_ms"):
            d, lo, hi = stats.paired_diff_ci(
                records["chosen"][m], records[ref][m], pid, n_boot=2000
            )
            deltas[f"chosen-{ref} {m}"] = [d, lo, hi]
    args.out.mkdir(parents=True)
    summary = {
        "rule": f"min holdout template MAE s.t. holdout MAE <= {MAX_MAE} - {MARGIN} mV",
        "chosen": chosen,
        "holdout": table,
        "fold9": fold9,
        "fold9_deltas_ci95": deltas,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        args.out / "predictions.npz",
        history=data["history"],
        target=data["target"],
        sn4=data["sn4"],
        ecg_id=data["ecg_id"],
        patient_id=data["patient_id"],
        pred_gated=preds["gated"].astype(np.float32),
        pred_shape_preserving=chosen_pred.astype(np.float32),
    )
    print(json.dumps({"chosen": chosen, "fold9": fold9, "deltas": deltas}, indent=2))


if __name__ == "__main__":
    main()
