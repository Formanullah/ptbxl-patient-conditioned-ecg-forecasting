"""Read PTB-XL, remove defective records, split by patient and load prepared arrays.

Prepared arrays per split (``data/preprocessed/<split>/``):

    history.npy  (n, history, 12)  observed signal, mV
    target.npy   (n, horizon, 12)  true future, mV
    sn4.npy      (n, horizon, 12)  repeated-cycle baseline computed from the history only
    meta.csv     ecg_id, patient_id, fold
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

FS = 100  # Hz
N_SAMPLES = 1000
USABLE_SAMPLES = 990  # the last 10 samples of every 100 Hz record are a conversion artefact
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

# Defect rules, evaluated on the full record.
DROPOUT_MIN_RUN = 50  # identical consecutive samples (0.5 s) in a lead
PLATEAU_MIN_RUN = 5  # samples clipped at the lead's own max/min ...
PLATEAU_MIN_ABS = 1.0  # ... when that value is at least 1 mV
LEAD_RESIDUAL_MAX = 0.01  # mV RMS deviation from Einthoven/Goldberger relations


@dataclass
class Split:
    """One prepared split. Arrays are memory-mapped (read-only)."""

    history: np.ndarray
    target: np.ndarray
    sn4: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.meta)

    def subset(self, index: np.ndarray) -> Split:
        return Split(
            self.history[index],
            self.target[index],
            self.sn4[index],
            self.meta.iloc[index].reset_index(drop=True),
        )


def load_metadata(root: Path, folds: tuple[int, ...]) -> pd.DataFrame:
    """Records of the given official folds (never built from the malformed ``RECORDS`` file)."""
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    db = db[db.strat_fold.isin(folds)]
    return db[["patient_id", "strat_fold", "filename_lr"]].rename(columns={"strat_fold": "fold"})


def sample_patients(meta: pd.DataFrame, max_patients: int | None, seed: int) -> pd.DataFrame:
    """Keep all records of at most ``max_patients`` randomly chosen patients."""
    if max_patients is None:
        return meta
    patients = meta.patient_id.unique()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(patients, size=min(max_patients, len(patients)), replace=False)
    return meta[meta.patient_id.isin(chosen)]


def read_record(path: Path) -> np.ndarray:
    """One 100 Hz record in mV, shape (1000, 12)."""
    import wfdb

    signal = wfdb.rdsamp(str(path))[0].astype(np.float32)
    if signal.shape != (N_SAMPLES, len(LEADS)):
        raise ValueError(f"{path}: unexpected shape {signal.shape}")
    return signal


def read_records(root: Path, meta: pd.DataFrame, workers: int) -> np.ndarray:
    paths = [root / f for f in meta.filename_lr]
    with Pool(workers) as pool:
        return np.stack(pool.map(read_record, paths, chunksize=64))


def longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of ``True`` values in a 1-D boolean array."""
    if not mask.any():
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return int((edges[1::2] - edges[::2]).max())


def is_defective(record: np.ndarray) -> bool:
    """Signal dropout, clipping, or limb leads inconsistent with leads I and II."""
    x = record.astype(np.float64)
    leads = range(x.shape[1])
    dropout = max(longest_run(np.diff(x[:, j]) == 0) + 1 for j in leads)
    plateau = max(
        (
            longest_run(x[:, j] == v)
            for j in leads
            for v in (x[:, j].max(), x[:, j].min())
            if abs(v) >= PLATEAU_MIN_ABS
        ),
        default=0,
    )
    i, ii = x[:, 0], x[:, 1]
    derived = (ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2)  # III, aVR, aVL, aVF
    residual = max(np.sqrt(((x[:, 2 + k] - d) ** 2).mean()) for k, d in enumerate(derived))
    return bool(
        dropout >= DROPOUT_MIN_RUN or plateau >= PLATEAU_MIN_RUN or residual > LEAD_RESIDUAL_MAX
    )


def split_window(records: np.ndarray, history: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Observed history and true future. Models may only ever see the history."""
    if history + horizon > USABLE_SAMPLES:
        raise ValueError("history + horizon exceeds the usable record length")
    return records[:, :history], records[:, history : history + horizon]


def save_split(directory: Path, split: Split) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("history", "target", "sn4"):
        np.save(directory / f"{name}.npy", getattr(split, name).astype(np.float32))
    split.meta.to_csv(directory / "meta.csv", index=False)


def load_split(prepared_dir: Path, name: str) -> Split:
    """Load a split written by ``python -m src.preprocessing``."""
    directory = Path(prepared_dir) / name
    if (
        Path(prepared_dir) == Path("data/preprocessed")
        and not Path(prepared_dir).exists()
        and (Path("data") / name / "meta.csv").exists()
    ):
        directory = Path("data") / name
    if not (directory / "meta.csv").exists():
        hint = " --include-test" if name == "test" else ""
        raise FileNotFoundError(
            f"{directory} not found; run `python -m src.preprocessing{hint}` first"
        )
    arrays = {
        n: np.load(directory / f"{n}.npy", mmap_mode="r") for n in ("history", "target", "sn4")
    }
    return Split(meta=pd.read_csv(directory / "meta.csv"), **arrays)
