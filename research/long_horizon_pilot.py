"""Exploratory longer-horizon CNN-LSTM training on development folds only.

Run from the repository root; see ``--help`` and the README for the protocol.
All scores are calculated on the original 100 Hz grid.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase0_feasibility as p0  # noqa: E402

from ptbxl_forecast import metrics, stats  # noqa: E402
from ptbxl_forecast.config import load_config  # noqa: E402
from ptbxl_forecast.data import load_dataset  # noqa: E402
from ptbxl_forecast.models import (  # noqa: E402
    CNNLSTMForecaster,
    GatedBaselineCNNLSTM,
    WarpedBaselineCNNLSTM,
)
from ptbxl_forecast.preprocessing import Pipeline, pack_baseline  # noqa: E402
from ptbxl_forecast.splits import patient_holdout  # noqa: E402
from ptbxl_forecast.training import predict, train_forecaster  # noqa: E402

SUITE = ("mae", "dtw_mae", "template_mae", "beat_timing_ms")
# All but "plain" use the sn4 skip path: "gated" scales sn4 by sigmoid(gate),
# "floor" keeps at least --gate-floor of it, "additive" keeps all of it (no gate), and
# "warp" keeps all of it after a learned per-record time shift and period scaling.
MODELS = ("gated", "floor", "additive", "warp", "plain")


class RatePipeline:
    """Apply the 100 Hz history pipeline, then resample history and target separately."""

    def __init__(
        self, base: Pipeline, history: int, horizon: int, rate: int, gated: bool, pack_len=None
    ):
        if rate not in (50, 100):
            raise ValueError("rate must be 50 or 100 Hz")
        if history % 2 or horizon % 2 or horizon > history:
            raise ValueError("history and horizon must be even, with horizon <= history")
        self.base, self.history, self.horizon = base, history, horizon
        self.factor, self.gated = 100 // rate, gated
        # Packed baseline length: the horizon, or longer for the warp's extended sn4.
        self.pack_len = pack_len or horizon

    def fit(self, x, ids):
        self.base.fit(x[..., :12], ids)
        return self

    def down(self, x):
        if self.factor == 1:
            return x
        return resample_poly(x, 1, self.factor, axis=1, padtype="line")

    def inputs(self, x):
        features = self.down(self.base.inputs(x[..., :12]))
        if not self.gated:
            return features
        # The stored baseline is a forecast, not an extension of the observed signal.
        baseline = self.down(x[:, -self.pack_len :, 12:])
        packed = np.zeros((*features.shape[:2], 12), dtype=features.dtype)
        packed[:, -baseline.shape[1] :] = baseline
        return np.concatenate((features, packed), axis=2)

    def targets(self, y, x):
        return self.down(self.base.targets(y[..., :12], x[..., :12]))

    def outputs(self, pred, x):
        if self.factor != 1:
            pred = resample_poly(pred, self.factor, 1, axis=1, padtype="line")
        return self.base.outputs(pred, x[..., :12])


def pick_patients(meta, count, seed):
    """Sample ``count`` patients reproducibly; ``count=0`` keeps every patient."""
    patients = np.sort(meta.patient_id.unique())
    if count == 0:
        return meta
    if count < 0 or count > len(patients):
        raise ValueError(f"patient count must be between 0 (all) and {len(patients)}")
    selected = np.random.default_rng(seed).permutation(patients)[:count]
    return meta[meta.patient_id.isin(selected)]


def baseline(records, history, horizon):
    out = []
    for record in records:
        hist = record[:history].astype(np.float64)
        period, _ = p0.estimate_period(hist, p0.rpeaks(hist[:, 1]))
        out.append(p0.seasonal(hist, period, horizon, p0.K_CYCLES))
    return np.asarray(out, dtype=np.float32)


def baseline_ext(records, history, horizon, margin):
    """sn4 for times ``-margin .. horizon + margin - 1`` after the history.

    Uses the same period and cycles as ``baseline``, so the middle ``horizon`` samples equal
    it exactly; the margins let a time-warped sn4 be read beyond the forecast window."""
    t = np.arange(-margin, horizon + margin)
    out = []
    for record in records:
        hist = record[:history].astype(np.float64)
        period, _ = p0.estimate_period(hist, p0.rpeaks(hist[:, 1]))
        n, t0 = len(hist), np.arange(horizon)
        cycles = 0
        while cycles < p0.K_CYCLES:
            if (n + t0 - period * (np.ceil((t0 + 1) / period) + cycles)).min() < 0:
                break
            cycles += 1
        if cycles == 0:  # as in p0.seasonal: one wrapped cycle
            out.append(p0.lerp(hist, n - period + (t % period)))
            continue
        m0 = np.maximum(np.ceil((t + 1) / period), 1)
        total, count, levels = 0.0, 0, []
        for k in range(cycles):
            start = int(round(n - period * (k + 1)))
            levels.append(hist[max(start, 0) : int(round(n - period * k))].mean(axis=0))
            pos = n + t - period * (m0 + k)
            valid = (pos >= 0)[:, None]
            total = total + valid * (p0.lerp(hist, pos) - levels[k])
            count = count + valid
        out.append(total / count + levels[0])
    return np.asarray(out, dtype=np.float32)


def warp_margin(horizon, max_shift, max_scale):
    return int(np.ceil(max_shift + (horizon - 1) * max_scale)) + 1


def load_checkpoint(path):
    """Restore a saved model and its fixed, non-fitted preprocessing pipeline."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["filter"] != "decompose_0.67" or checkpoint["scaler"] != "none":
        raise ValueError("unsupported checkpoint preprocessing")
    if checkpoint["model"] not in MODELS:
        raise ValueError("unsupported checkpoint model")
    gated = checkpoint["model"] != "plain"
    warp = checkpoint["model"] == "warp"
    cls = WarpedBaselineCNNLSTM if warp else GatedBaselineCNNLSTM if gated else CNNLSTMForecaster
    model = cls(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    pipe = RatePipeline(
        Pipeline(checkpoint["filter"], checkpoint["scaler"], False),
        checkpoint["history"],
        checkpoint["horizon"],
        checkpoint["rate"],
        gated,
        checkpoint["horizon"] + 2 * checkpoint["model_kwargs"]["margin"] if warp else None,
    )
    pipe.fit(np.zeros((1, checkpoint["history"], 12)), [0])
    return model, pipe


_JOB_STATE: dict = {}


def _train_job(job):
    """Train one (rate, hidden, seed) model and return its fold-9 forecast."""
    rate, hidden, seed = job
    st = _JOB_STATE
    args, h, f = st["args"], st["h"], st["f"]
    gated = args.model != "plain"
    data = st["packed"] if gated else st["records"]
    margin = st["margin"]
    pack_len = f + 2 * margin if args.model == "warp" else None
    pipe = RatePipeline(Pipeline("decompose_0.67", "none", False), h, f, rate, gated, pack_len)
    pipe.fit(data[0][:, :h], st["train"].index)
    size = {
        "in_channels": 24,
        "out_leads": 12,
        "horizon": f // pipe.factor,
        "hidden": hidden,
        "width": 64,
        "layers": 2,
    }
    if args.model == "additive":
        size["additive"] = True
    elif args.model == "floor":
        size["gate_floor"] = args.gate_floor
    elif args.model == "warp":
        size.update(margin=margin, max_shift=args.warp_shift, max_scale=args.warp_scale)
    if args.model == "warp":
        model = WarpedBaselineCNNLSTM(**size)
    else:
        model = GatedBaselineCNNLSTM(**size) if gated else CNNLSTMForecaster(**size)
    print(f"training rate={rate} Hz hidden={hidden} seed={seed}", flush=True)
    info = train_forecaster(
        model,
        pipe,
        data[0],
        data[1],
        h,
        f,
        seed,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        batch_size=args.batch,
        threads=args.threads,
    )
    if args.save_checkpoints:
        checkpoint_dir = st["checkpoint_dir"]
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = checkpoint_dir / f"{args.model}_{rate}hz_h{hidden}_s{seed}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model": args.model,
                "model_kwargs": size,
                "history": h,
                "horizon": f,
                "rate": rate,
                "seed": seed,
                "best_epoch": info["best_epoch"],
                "filter": "decompose_0.67",
                "scaler": "none",
            },
            checkpoint,
        )
        info["checkpoint"] = str(checkpoint)
    pred = predict(model, pipe, data[2][:, :h])
    print(
        f"  rate={rate} hidden={hidden} seed={seed}: best epoch {info['best_epoch']}, "
        f"holdout L1 {info['best_holdout_l1']:.5f}, {info['seconds']:.1f} s",
        flush=True,
    )
    return {"rate": rate, "hidden": hidden, "pred": pred, "info": info}


def run(args):
    if args.history + args.horizon > 990:
        raise ValueError("history + horizon must fit inside the trimmed 990-sample record")
    if min(args.epochs, args.patience, args.batch, args.threads, args.jobs) < 1:
        raise ValueError("epochs, patience, batch, threads, and jobs must be positive")
    if args.lr <= 0 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("learning rate must be positive and seeds must be distinct")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}; choose another --output")
    checkpoint_dir = args.output.with_name(args.output.stem + "_checkpoints")
    if args.save_checkpoints and checkpoint_dir.exists():
        raise FileExistsError(f"refusing to overwrite {checkpoint_dir}")
    pred_path = args.output.with_suffix(".predictions.npz")
    if args.save_predictions and pred_path.exists():
        raise FileExistsError(f"refusing to overwrite {pred_path}")
    cfg = load_config()
    meta, sig, _ = load_dataset(cfg, "dev", cache_dir=".cache/data", workers=1)
    parts = patient_holdout(meta[meta.strat_fold != 9], 0.2, seed=0)
    train = pick_patients(parts["train"], args.train_patients, 0)
    hold = pick_patients(parts["val"], args.holdout_patients, 1)
    ev = pick_patients(meta[meta.strat_fold == 9], args.eval_patients, 2)
    row = meta.index.get_indexer
    records = [sig[row(part.index), : args.history + args.horizon] for part in (train, hold, ev)]
    h, f = args.history, args.horizon
    print(
        f"patients: train={train.patient_id.nunique()}, holdout={hold.patient_id.nunique()}, "
        f"fold9={ev.patient_id.nunique()}; records={[len(r) for r in records]}",
        flush=True,
    )
    print("Computing causal sn4 forecasts from histories only...", flush=True)
    margin = 0
    if args.model == "warp":
        margin = warp_margin(f, args.warp_shift, args.warp_scale)
        if args.rates != [100] or 2 * margin + f > h:
            raise ValueError("--model warp needs --rates 100 and horizon + 2 * margin <= history")
        exts = [baseline_ext(rec, h, f, margin) for rec in records]
        bases = [e[:, margin : margin + f] for e in exts]
        packed = [pack_baseline(rec, e, h) for rec, e in zip(records, exts, strict=True)]
    else:
        bases = [baseline(rec, h, f) for rec in records]
        packed = [pack_baseline(rec, b, h) for rec, b in zip(records, bases, strict=True)]
    x, y = records[2][:, :h].astype(np.float64), records[2][:, h : h + f].astype(np.float64)
    true_peaks = [metrics.detect_beats(x[i], y[i]) for i in range(len(y))]
    patients = ev.patient_id.to_numpy()

    def score(pred):
        result = metrics.evaluate(x, y, pred, true_peaks=true_peaks)
        return {name: stats.patient_macro(result[name], patients) for name in SUITE}

    result = {
        "protocol": vars(args) | {"output": str(args.output)},
        "patient_counts": [int(part.patient_id.nunique()) for part in (train, hold, ev)],
        "record_counts": [len(r) for r in records],
        "references": {
            "flat": score(np.repeat(np.median(x, axis=1, keepdims=True), f, axis=1)),
            "sn4": score(bases[2].astype(np.float64)),
        },
        "runs": [],
    }
    jobs = [(r, n, s) for r in args.rates for n in args.hidden for s in args.seeds]
    _JOB_STATE.update(args=args, packed=packed, records=records, train=train, h=h, f=f)
    _JOB_STATE["margin"] = margin
    _JOB_STATE["checkpoint_dir"] = checkpoint_dir
    if args.jobs > 1:
        # Fork shares the loaded signals with workers instead of pickling them per job.
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(min(args.jobs, len(jobs))) as pool:
            outcomes = pool.map(_train_job, jobs, chunksize=1)
    else:
        outcomes = [_train_job(job) for job in jobs]
    saved = {}
    for rate in args.rates:
        for hidden in args.hidden:
            done = [o for o in outcomes if o["rate"] == rate and o["hidden"] == hidden]
            ensemble = np.mean([o["pred"] for o in done], axis=0)
            scores = score(ensemble)
            logs = [o["info"] for o in done]
            result["runs"].append({"rate": rate, "hidden": hidden, "scores": scores, "seeds": logs})
            saved[f"pred_{rate}hz_h{hidden}"] = ensemble.astype(np.float32)
            print(f"rate={rate} Hz hidden={hidden} fold-9 ensemble: {scores}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.save_predictions:
        np.savez_compressed(
            pred_path,
            history=x.astype(np.float32),
            target=y.astype(np.float32),
            sn4=bases[2],
            ecg_id=ev.index.to_numpy(),
            patient_id=patients,
            **saved,
        )
        result["predictions"] = str(pred_path)
        print(f"Saved {pred_path}", flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="gated")
    p.add_argument("--gate-floor", type=float, default=0.5, help="minimum gate for --model floor")
    p.add_argument("--warp-shift", type=float, default=20.0, help="max |shift| (samples), warp")
    p.add_argument("--warp-scale", type=float, default=0.08, help="max |period change|, warp")
    p.add_argument("--history", type=int, default=600, help="history samples at 100 Hz")
    p.add_argument("--horizon", type=int, default=390, help="forecast samples at 100 Hz")
    p.add_argument("--rates", type=int, nargs="+", choices=(50, 100), default=[100, 50])
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    p.add_argument("--train-patients", type=int, default=400, help="0 = all")
    p.add_argument("--holdout-patients", type=int, default=300, help="0 = all")
    p.add_argument("--eval-patients", type=int, default=300, help="0 = all fold-9 patients")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--jobs", type=int, default=1, help="models trained in parallel")
    p.add_argument("--save-checkpoints", action="store_true", help="save each trained model")
    p.add_argument(
        "--save-predictions", action="store_true", help="save fold-9 inputs and forecasts"
    )
    p.add_argument("--output", type=Path, default=Path("results/long_horizon_pilot.json"))
    args = p.parse_args()
    if any(n <= 0 for n in args.hidden) or args.history <= 0 or args.horizon <= 0:
        p.error("history, horizon, and hidden sizes must be positive")
    if args.horizon > args.history or args.history % 2 or args.horizon % 2:
        p.error("history and horizon must be even, with horizon <= history")
    if not 0.0 < args.gate_floor < 1.0:
        p.error("--gate-floor must be between 0 and 1")
    if args.warp_shift < 0 or not 0 <= args.warp_scale < 1:
        p.error("--warp-shift must be >= 0 and --warp-scale in [0, 1)")
    run(args)


if __name__ == "__main__":
    main()
