from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import ecg_loader as data
from src.config import DEFAULT_CONFIG, load_config
from tests.conftest import make_split, synthetic_records


def test_longest_run():
    assert data.longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == 3
    assert data.longest_run(np.zeros(5, bool)) == 0


def consistent_limb_leads(record: np.ndarray) -> np.ndarray:
    i, ii = record[:, 0], record[:, 1]
    record = record.copy()
    record[:, 2:6] = np.stack([ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2], axis=1)
    return record


def test_defect_rules():
    clean = consistent_limb_leads(synthetic_records(1, length=1000)[0])
    assert not data.is_defective(clean)
    dropout = clean.copy()
    dropout[100:200, 7] = 0.2
    assert data.is_defective(dropout)
    swapped = clean.copy()
    swapped[:, 2] = clean[:, 3]
    assert data.is_defective(swapped)


def test_sample_patients_keeps_whole_patients():
    meta = pd.DataFrame({"patient_id": [1, 1, 2, 3, 3, 3, 4]})
    kept = data.sample_patients(meta, 2, seed=0)
    assert kept.patient_id.nunique() == 2
    for patient in kept.patient_id.unique():
        assert (kept.patient_id == patient).sum() == (meta.patient_id == patient).sum()
    assert data.sample_patients(meta, None, seed=0) is meta


def test_split_window():
    records = np.zeros((3, 1000, 12))
    history, target = data.split_window(records, 700, 290)
    assert history.shape == (3, 700, 12) and target.shape == (3, 290, 12)
    with pytest.raises(ValueError):
        data.split_window(records, 700, 300)


def test_save_and_load_split(tmp_path):
    split = make_split(4, seed=0, first_patient=0)
    data.save_split(tmp_path / "val", split)
    loaded = data.load_split(tmp_path, "val")
    np.testing.assert_allclose(loaded.history, split.history)
    assert list(loaded.meta.ecg_id) == list(split.meta.ecg_id)
    with pytest.raises(FileNotFoundError, match="--include-test"):
        data.load_split(tmp_path, "test")


def test_config_rejects_overlapping_folds(tmp_path):
    text = Path("configs/base.yaml").read_text().replace("val_folds: [9]", "val_folds: [8]")
    path = tmp_path / "config.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="overlap"):
        load_config(path)


def test_legacy_and_current_dataset_locations(tmp_path, monkeypatch):
    config_text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    DEFAULT_CONFIG.parent.mkdir()
    DEFAULT_CONFIG.write_text(config_text, encoding="utf-8")
    cfg = load_config("configs/training.yaml")
    assert cfg.data.root == Path("data/raw/PTB-XL")
    assert cfg.data.prepared_dir == Path("data/preprocessed")

    legacy = Path("PTB-XL")
    legacy.mkdir()
    (legacy / "ptbxl_database.csv").touch()
    assert load_config().data.root == legacy
    cfg.data.root.mkdir(parents=True)
    assert load_config().data.root == cfg.data.root

    split = make_split(4, seed=0, first_patient=0)
    data.save_split(Path("data/val"), split)
    np.testing.assert_array_equal(
        data.load_split(cfg.data.prepared_dir, "val").history, split.history
    )
    data.save_split(cfg.data.prepared_dir / "train", split)
    with pytest.raises(FileNotFoundError):
        data.load_split(cfg.data.prepared_dir, "val")
