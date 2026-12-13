"""Load trained runs and forecast, including the additive/gated blend.

A model's forecast is the average over all its trained seeds (an ensemble). The latest
model, ``blend``, averages the ``additive`` and ``gated`` ensembles with the weights in
``blend`` of the configuration. ``flat`` and ``sn4`` need no training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.baselines import flat
from src.config import Config
from src.ecg_loader import Split
from src.models import MODEL_NAMES, build_model
from src.train import pick_device

FORECASTS = (*MODEL_NAMES, "blend", "sn4", "flat")


def load_model(path: Path) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(
        checkpoint["model"], checkpoint["settings"], checkpoint["history"], checkpoint["horizon"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def checkpoints(cfg: Config, model_name: str) -> list[Path]:
    paths = sorted((cfg.experiments_dir / model_name).glob("seed*/model.pt"))
    if not paths:
        raise FileNotFoundError(
            f"no trained {model_name} runs in {cfg.experiments_dir / model_name}; "
            f"run `python -m src.train --model {model_name}` first"
        )
    return paths


@torch.no_grad()
def predict_model(
    model: torch.nn.Module, split: Split, device: torch.device, batch_size: int = 512
) -> np.ndarray:
    model.to(device)
    out = []
    for start in range(0, len(split), batch_size):
        batch = slice(start, start + batch_size)
        history = torch.from_numpy(np.array(split.history[batch], dtype=np.float32))
        sn4 = torch.from_numpy(np.array(split.sn4[batch], dtype=np.float32))
        out.append(model(history.to(device), sn4.to(device)).cpu().numpy())
    return np.concatenate(out)


def forecast(cfg: Config, name: str, split: Split) -> tuple[np.ndarray, int]:
    """Forecasts of ``name`` for every record of ``split`` and the number of models used."""
    if name == "flat":
        return flat(np.asarray(split.history), cfg.data.horizon), 0
    if name == "sn4":
        return np.asarray(split.sn4, dtype=np.float32), 0
    if name == "blend":
        total, used = 0.0, 0
        for part, weight in cfg.blend.items():
            prediction, n = forecast(cfg, part, split)
            total, used = total + weight * prediction, used + n
        return total.astype(np.float32), used
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown forecast {name!r}; choose from {FORECASTS}")

    torch.set_num_threads(cfg.training.threads)
    device = pick_device(cfg.training.device)
    paths = checkpoints(cfg, name)
    total = sum(predict_model(load_model(p), split, device) for p in paths)
    return (total / len(paths)).astype(np.float32), len(paths)
