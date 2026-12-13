"""Shared test helpers: synthetic ECG-like records and a tiny prepared dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.ecg_loader import Split, save_split

HISTORY, HORIZON = 700, 290


def synthetic_records(n: int, seed: int = 0, length: int = HISTORY + HORIZON) -> np.ndarray:
    """Periodic beats (narrow R spike + wider T wave) with per-record rate and gain."""
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    records = np.empty((n, length, 12), dtype=np.float32)
    for i in range(n):
        period = rng.uniform(70, 100)
        phase = (t - rng.uniform(0, period)) % period
        beat = np.exp(-0.5 * (phase / 1.5) ** 2) + 0.3 * np.exp(-0.5 * ((phase - 30) / 6) ** 2)
        gains = rng.uniform(0.5, 1.5, 12)
        records[i] = (beat[:, None] * gains + 0.01 * rng.standard_normal((length, 12))).astype(
            np.float32
        )
    return records


def make_split(n: int, seed: int, first_patient: int) -> Split:
    records = synthetic_records(n, seed)
    history, target = records[:, :HISTORY], records[:, HISTORY:]
    meta = pd.DataFrame(
        {
            "ecg_id": np.arange(n) + first_patient * 10,
            "patient_id": first_patient + np.arange(n) // 2,
            "fold": 1,
        }
    )
    sn4 = history[:, -HORIZON:].copy()  # cheap stand-in for the baseline
    return Split(history, target, sn4, meta)


@pytest.fixture
def tiny_project(tmp_path: Path) -> Path:
    """Config and prepared train/val splits small enough to train in seconds."""
    raw = yaml.safe_load(Path("configs/base.yaml").read_text())
    raw["data"]["prepared_dir"] = str(tmp_path / "data")
    raw["data"]["workers"] = 1
    raw["training"].update(epochs=2, patience=1, batch_size=8, threads=1, device="cpu")
    for name in ("cnn_lstm", "gated", "additive"):
        raw["models"][name] = {"width": 8, "hidden": 16, "layers": 1}
    raw["models"]["transformer"] = {
        "token": 10,
        "d_model": 16,
        "heads": 2,
        "enc_layers": 1,
        "dec_layers": 1,
        "ff": 32,
        "dropout": 0.0,
    }
    raw["paths"] = {
        "experiments": str(tmp_path / "experiments"),
        "outputs": str(tmp_path / "outputs"),
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    save_split(tmp_path / "data" / "train", make_split(24, seed=1, first_patient=0))
    save_split(tmp_path / "data" / "val", make_split(8, seed=2, first_patient=1000))
    return config
