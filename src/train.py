"""Step 2: train one model with one seed.

    python -m src.train --model gated --seed 42

Trains with L1 loss on the train split and stops early when the validation error has
not improved for ``training.patience`` epochs; the best epoch's weights are kept. Saves
to ``experiments/<model>/seed<seed>/``:

    model.pt            weights and model settings
    history.csv         train and validation L1 per epoch
    learning_curve.png  the same, as a plot (a growing gap means overfitting)
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.figure import Figure

# Support running this file directly from the checkout.
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_CONFIG, Config, TrainingConfig, load_config
from src.ecg_loader import Split, load_split
from src.models import MODEL_NAMES, build_model


def seed_everything(seed: int) -> torch.Generator:
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_tensors(split: Split) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.from_numpy(np.array(a, dtype=np.float32))
        for a in (split.history, split.sn4, split.target)
    )


@torch.no_grad()
def mean_l1(
    model: torch.nn.Module,
    tensors: tuple[torch.Tensor, ...],
    device: torch.device,
    batch_size: int = 512,
) -> float:
    model.eval()
    history, sn4, target = tensors
    total = 0.0
    for start in range(0, len(history), batch_size):
        batch = slice(start, start + batch_size)
        pred = model(history[batch].to(device), sn4[batch].to(device))
        total += torch.abs(pred - target[batch].to(device)).sum().item()
    return total / target.numel()


def fit(
    model: torch.nn.Module,
    train: Split,
    val: Split,
    settings: TrainingConfig,
    seed: int,
    log=print,
) -> pd.DataFrame:
    """Train ``model`` in place; it ends with the weights of the best validation epoch."""
    generator = seed_everything(seed)
    torch.set_num_threads(settings.threads)
    device = pick_device(settings.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    train_t, val_t = to_tensors(train), to_tensors(val)
    history, sn4, target = train_t

    best_l1, best_state, epochs_without_gain, rows = np.inf, None, 0, []
    for epoch in range(1, settings.epochs + 1):
        start = time.perf_counter()
        model.train()
        order = torch.randperm(len(history), generator=generator)
        losses = []
        for i in range(0, len(order), settings.batch_size):
            batch = order[i : i + settings.batch_size]
            pred = model(history[batch].to(device), sn4[batch].to(device))
            loss = torch.nn.functional.l1_loss(pred, target[batch].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.item())

        val_l1 = mean_l1(model, val_t, device)
        rows.append({"epoch": epoch, "train_l1": float(np.mean(losses)), "val_l1": val_l1})
        log(
            f"epoch {epoch:3d}  train L1 {rows[-1]['train_l1']:.5f}  "
            f"val L1 {val_l1:.5f}  ({time.perf_counter() - start:.0f} s)"
        )
        if val_l1 < best_l1 - 1e-6:
            best_l1, best_state, epochs_without_gain = val_l1, copy.deepcopy(model.state_dict()), 0
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= settings.patience:
                log(f"early stop: no validation gain for {settings.patience} epochs")
                break

    model.load_state_dict(best_state)
    return pd.DataFrame(rows)


def run_dir(cfg: Config, model_name: str, seed: int) -> Path:
    return cfg.experiments_dir / model_name / f"seed{seed}"


def plot_learning_curve(history: pd.DataFrame, path: Path, title: str) -> None:
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(history.epoch, history.train_l1, label="train")
    ax.plot(history.epoch, history.val_l1, label="validation")
    best = history.loc[history.val_l1.idxmin()]
    ax.axvline(best.epoch, color="grey", linestyle=":", label=f"best epoch {int(best.epoch)}")
    ax.set(xlabel="epoch", ylabel="L1 (mV)", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, help="override training.epochs")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    args = parser.parse_args()

    cfg = load_config(args.config)
    settings = cfg.training
    if args.epochs is not None:
        settings = TrainingConfig(**{**settings.__dict__, "epochs": args.epochs})
    out = run_dir(cfg, args.model, args.seed)
    if (out / "model.pt").exists() and not args.overwrite:
        raise SystemExit(f"{out} already exists; use --overwrite or another --seed")
    out.mkdir(parents=True, exist_ok=True)

    train, val = (
        load_split(cfg.data.prepared_dir, "train"),
        load_split(cfg.data.prepared_dir, "val"),
    )
    print(f"train {len(train)} records, val {len(val)} records")
    model_settings = cfg.models[args.model]
    model = build_model(args.model, model_settings, cfg.data.history, cfg.data.horizon)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()):,} parameters")

    history = fit(model, train, val, settings, args.seed)
    torch.save(
        {
            "model": args.model,
            "settings": model_settings,
            "history": cfg.data.history,
            "horizon": cfg.data.horizon,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        },
        out / "model.pt",
    )
    history.to_csv(out / "history.csv", index=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg.raw, sort_keys=False))
    plot_learning_curve(history, out / "learning_curve.png", f"{args.model}, seed {args.seed}")
    best = history.loc[history.val_l1.idxmin()]
    print(f"best epoch {int(best.epoch)}: val L1 {best.val_l1:.5f}; saved to {out}")


if __name__ == "__main__":
    main()
