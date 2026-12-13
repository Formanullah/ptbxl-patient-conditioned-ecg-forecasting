"""Load ``configs/base.yaml`` into typed, read-only settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path("configs/base.yaml")
DEFAULT_DATA_ROOT = Path("data/raw/PTB-XL")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DataConfig:
    root: Path
    prepared_dir: Path
    history: int
    horizon: int
    train_folds: tuple[int, ...]
    val_folds: tuple[int, ...]
    test_folds: tuple[int, ...]
    max_patients: dict[str, int | None]
    subset_seed: int
    workers: int

    def folds(self, split: str) -> tuple[int, ...]:
        return {"train": self.train_folds, "val": self.val_folds, "test": self.test_folds}[split]


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    patience: int
    batch_size: int
    lr: float
    weight_decay: float
    threads: int
    device: str


@dataclass(frozen=True)
class Config:
    data: DataConfig
    training: TrainingConfig
    models: dict[str, dict[str, Any]]
    blend: dict[str, float]
    experiments_dir: Path
    outputs_dir: Path
    raw: dict[str, Any] = field(repr=False)


def resolve_data_root(path: Path = DEFAULT_DATA_ROOT) -> Path:
    """Prefer the configured path and detect a complete legacy directory layout."""
    legacy = Path("PTB-XL")
    if (
        path == DEFAULT_DATA_ROOT
        and not path.exists()
        and (legacy / "ptbxl_database.csv").is_file()
    ):
        return legacy
    return path


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Read and validate a YAML configuration file."""
    path = Path(path)
    if path == Path("configs/training.yaml") and not path.exists():
        path = DEFAULT_CONFIG
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    d, t, p = raw["data"], raw["training"], raw["paths"]
    data = DataConfig(
        root=resolve_data_root(Path(d["root"])),
        prepared_dir=Path(d["prepared_dir"]),
        history=int(d["history"]),
        horizon=int(d["horizon"]),
        train_folds=tuple(d["train_folds"]),
        val_folds=tuple(d["val_folds"]),
        test_folds=tuple(d["test_folds"]),
        max_patients={s: d["max_patients"].get(s) for s in SPLITS},
        subset_seed=int(d["subset_seed"]),
        workers=int(d["workers"]),
    )
    training = TrainingConfig(
        epochs=int(t["epochs"]),
        patience=int(t["patience"]),
        batch_size=int(t["batch_size"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        threads=int(t["threads"]),
        device=str(t["device"]),
    )
    cfg = Config(
        data=data,
        training=training,
        models=raw["models"],
        blend={k: float(v) for k, v in raw["blend"].items()},
        experiments_dir=Path(p["experiments"]),
        outputs_dir=Path(p["outputs"]),
        raw=raw,
    )
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    d = cfg.data
    folds = [set(d.train_folds), set(d.val_folds), set(d.test_folds)]
    if any(a & b for i, a in enumerate(folds) for b in folds[i + 1 :]):
        raise ValueError("train, val and test folds must not overlap")
    if d.history + d.horizon > 990:
        raise ValueError("history + horizon must fit in the 990 usable samples")
    if abs(sum(cfg.blend.values()) - 1.0) > 1e-6:
        raise ValueError("blend weights must sum to 1")
