#!/usr/bin/env bash
# Run from this checkout. The default mode is the configured 60-epoch study.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-}
mode=${2:-medium}
case "$mode" in
  medium) epochs=60 ;;
  pilot) epochs=2 ;;
  *) echo "Expected medium or pilot" >&2; exit 2 ;;
esac

python_bin=${PYTHON_BIN:-.venv/bin/python}
cfg=configs/cnn_lstm_tft.yaml
root="results/cnn_lstm_fusion_tft_7s3s/$mode"
suffix="P0_F0_lr0.0005_h16_e$epochs"
runs=("cnn_lstm_$suffix" "fusion_tft_$suffix")
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

case "$stage" in
  forecast)
    # Both models share a cohort, raw ECG history, and validation targets.
    for model in cnn_lstm fusion_tft; do
      if [[ -f "$root/checkpoints/${model}_$suffix/last.pt" ]]; then
        "$python_bin" src/pipeline.py train --config "$cfg" --mode "$mode" --model "$model" --resume
      else
        "$python_bin" src/pipeline.py train --config "$cfg" --mode "$mode" --model "$model"
      fi
    done
    # Score each model's best validation checkpoint and print matched error tables.
    "$python_bin" src/pipeline.py evaluate --config "$cfg" --mode "$mode" --run "${runs[@]}"
    "$python_bin" tools/validation_pair.py compare --config "$cfg" --mode "$mode" --runs "${runs[@]}"
    ;;
  occlude)
    # Reuse finished ECG maps when resuming the cohort analysis.
    "$python_bin" tools/validation_pair.py occlude --config "$cfg" --mode "$mode" --runs "${runs[@]}"
    ;;
  *) echo "Usage: bash tools/run_validation_pair.sh {forecast|occlude} [medium|pilot]" >&2; exit 2 ;;
esac
