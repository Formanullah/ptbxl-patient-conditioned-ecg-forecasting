"""Step 1: read PTB-XL and write prepared arrays for each split.

    python -m src.preprocessing                 # train and val
    python -m src.preprocessing --include-test  # also the held-out test fold

Records with signal defects are removed, the last 10 samples are trimmed, and every
split holds whole patients (official PTB-XL folds), so no patient appears in two splits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# Support running this file directly from the checkout.
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import baselines
from src import ecg_loader as data
from src.config import DEFAULT_CONFIG, Config, load_config


def prepare_split(cfg: Config, name: str) -> dict[str, int]:
    d = cfg.data
    meta = data.load_metadata(d.root, d.folds(name))
    meta = data.sample_patients(meta, d.max_patients[name], d.subset_seed)
    records = data.read_records(d.root, meta, d.workers)

    with Pool(d.workers) as pool:
        defective = np.array(pool.map(data.is_defective, records, chunksize=64))
    meta, records = meta[~defective], records[~defective]
    history, target = data.split_window(records, d.history, d.horizon)

    with Pool(d.workers) as pool:
        sn4 = np.stack(pool.map(partial(baselines.sn4, horizon=d.horizon), history, chunksize=32))

    table = meta.reset_index()[["ecg_id", "patient_id", "fold"]]
    data.save_split(d.prepared_dir / name, data.Split(history, target, sn4, table))
    return {
        "records": len(table),
        "patients": int(table.patient_id.nunique()),
        "excluded_defective": int(defective.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--include-test", action="store_true", help="also prepare the test fold")
    parser.add_argument("--overwrite", action="store_true", help="replace prepared splits")
    args = parser.parse_args()

    cfg = load_config(args.config)
    splits = ["train", "val"] + (["test"] if args.include_test else [])
    summary = {}
    for name in splits:
        if (cfg.data.prepared_dir / name / "meta.csv").exists() and not args.overwrite:
            print(f"{name}: already prepared (use --overwrite to rebuild)")
            continue
        start = time.perf_counter()
        summary[name] = prepare_split(cfg, name)
        print(f"{name}: {summary[name]} in {time.perf_counter() - start:.0f} s")
    if summary:
        info = cfg.data.prepared_dir / "summary.json"
        previous = json.loads(info.read_text()) if info.exists() else {}
        info.write_text(json.dumps(previous | summary, indent=2))


if __name__ == "__main__":
    main()
