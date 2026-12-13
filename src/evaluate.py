"""Step 3: score a model (or baseline) and add it to the comparison table.

    python -m src.evaluate --model gated
    python -m src.evaluate --model blend          # latest model
    python -m src.evaluate --model sn4            # baseline, no training
    python -m src.evaluate --model gated --split test --allow-test   # once, at the end

Writes ``outputs/<split>/<model>/per_record.csv`` and ``summary.json`` and refreshes
``outputs/<split>/comparison.csv`` with every model scored on that split so far.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Support running this file directly from the checkout.
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import metrics
from src.config import DEFAULT_CONFIG, Config, load_config
from src.ecg_loader import Split, load_split
from src.forecaster import FORECASTS, forecast


def sample(split: Split, max_records: int | None, seed: int = 0) -> Split:
    if max_records is None or max_records >= len(split):
        return split
    index = np.sort(np.random.default_rng(seed).choice(len(split), max_records, replace=False))
    return split.subset(index)


def score(
    cfg: Config, name: str, split: Split, with_dtw: bool = True
) -> tuple[pd.DataFrame, dict[str, float]]:
    prediction, n_models = forecast(cfg, name, split)
    per_record = metrics.evaluate(
        split.history, split.target, prediction, with_dtw, workers=cfg.data.workers
    )
    summary = metrics.summarize(per_record, split.meta.patient_id)
    summary |= {"records": len(split), "patients": int(split.meta.patient_id.nunique())}
    summary["models_averaged"] = n_models
    return per_record, summary


def update_comparison(split_dir: Path) -> pd.DataFrame:
    rows = {
        p.parent.name: json.loads(p.read_text()) for p in sorted(split_dir.glob("*/summary.json"))
    }
    table = pd.DataFrame.from_dict(rows, orient="index").sort_values("mae")
    table.index.name = "model"
    table.to_csv(split_dir / "comparison.csv")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=FORECASTS)
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--allow-test", action="store_true", help="required for --split test")
    parser.add_argument("--max-records", type=int, help="random subset, for a quick check")
    parser.add_argument("--no-dtw", action="store_true", help="skip the slower DTW metric")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("the test split is for the final evaluation only: add --allow-test")

    cfg = load_config(args.config)
    split = sample(load_split(cfg.data.prepared_dir, args.split), args.max_records)
    per_record, summary = score(cfg, args.model, split, with_dtw=not args.no_dtw)

    out = cfg.outputs_dir / args.split / args.model
    out.mkdir(parents=True, exist_ok=True)
    per_record.insert(0, "ecg_id", split.meta.ecg_id.to_numpy())
    per_record.to_csv(out / "per_record.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    with pd.option_context(
        "display.float_format", "{:.5f}".format, "display.width", 160, "display.max_columns", None
    ):
        print(f"\nAll models on {args.split} (lower is better):")
        print(update_comparison(cfg.outputs_dir / args.split))


if __name__ == "__main__":
    main()
