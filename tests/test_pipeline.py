"""Run every command end to end on a tiny synthetic dataset."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

import evaluate
import memorization
import train
import visualize
from config import load_config


def run(module, monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    module.main()


def test_train_evaluate_plot_and_check(tiny_project, monkeypatch):
    cfg = load_config(tiny_project)
    config = ["--config", str(tiny_project)]
    for model in ("cnn_lstm", "transformer", "gated", "additive"):
        run(train, monkeypatch, "--model", model, *config)
        run_dir = cfg.experiments_dir / model / "seed42"
        assert (run_dir / "model.pt").exists() and (run_dir / "learning_curve.png").exists()
        assert len(pd.read_csv(run_dir / "history.csv")) >= 1

    with pytest.raises(SystemExit, match="already exists"):
        run(train, monkeypatch, "--model", "gated", *config)

    for model in ("blend", "sn4", "flat", "gated"):
        run(evaluate, monkeypatch, "--model", model, "--no-dtw", *config)
    comparison = pd.read_csv(cfg.outputs_dir / "val" / "comparison.csv", index_col="model")
    assert set(comparison.index) == {"blend", "sn4", "flat", "gated"}
    assert comparison.loc["blend", "models_averaged"] == 2
    assert np.isfinite(comparison.mae).all()

    with pytest.raises(SystemExit, match="allow-test"):
        run(evaluate, monkeypatch, "--model", "sn4", "--split", "test", *config)

    run(visualize, monkeypatch, "--model", "blend", "--with-sn4", *config)
    assert len(list((cfg.outputs_dir / "val" / "blend").glob("forecast_ecg*.png"))) == 3

    run(memorization, monkeypatch, "--model", "gated", *config)
    result = json.loads((cfg.outputs_dir / "val" / "gated" / "memorization.json").read_text())
    assert result["1_generalization"]["val_mae"] > 0
    assert result["curves"][0]["run"] == "seed42"
    assert len(result["interpretation"]) == 4


def test_lookup_finds_an_identical_history():
    from tests.conftest import make_split

    train_split = make_split(10, seed=7, first_patient=0)
    val_split = train_split.subset(np.array([3, 6]))
    copied = memorization.lookup_forecast(train_split, val_split)
    np.testing.assert_allclose(copied, val_split.target, atol=1e-5)
