#!/usr/bin/env bash
# Single-node entry point for the existing PROACT server. No training by default.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
action=${1:-help}
if [[ $# -gt 1 ]]; then echo "Expected one action." >&2; exit 2; fi
case "$action" in
  check|smoke|train|eval) ;;
  help|-h|--help)
    echo "bash train_lora.sh check   # CPU tokenizer check, no training"
    echo "bash train_lora.sh smoke   # train two steps and reload on dev"
    echo "bash train_lora.sh train   # full SFT or resume"
    echo "bash train_lora.sh eval    # evaluate and compare to the existing baseline"
    exit 0 ;;
  *) echo "Expected check, smoke, train or eval" >&2; exit 2 ;;
esac
export PYTHON=${PYTHON:-"$HOME/.venvs/proact/bin/python"}
export MODEL=${MODEL:-"$HOME/models/Qwen2.5-7B-Instruct"}
export WORK=${WORK:-work}
export DEVICE=${DEVICE:-cuda}
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export TRAIN_BATCH=${TRAIN_BATCH:-2} ACCUMULATION=${ACCUMULATION:-16}
export PREDICT_BATCH=${PREDICT_BATCH:-16}
if ! command -v "$PYTHON" >/dev/null; then echo "Set PYTHON to the proact interpreter." >&2; exit 2; fi
if [[ ! -f "$MODEL/config.json" ]]; then echo "Base model missing at $MODEL" >&2; exit 2; fi
if [[ "$action" == check || "$DEVICE" == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=""
  if [[ "$DEVICE" == cpu ]]; then export DTYPE=${DTYPE:-float32}; fi
else
  # Resolve the physical index before CUDA renumbers visible devices.
  uuid=$(nvidia-smi --id="${GPU_ID:-1}" --query-gpu=uuid --format=csv,noheader)
  [[ "$uuid" == GPU-* && "$uuid" != *$'\n'* ]] || { echo "Expected one GPU UUID" >&2; exit 2; }
  export CUDA_VISIBLE_DEVICES="$uuid"
  echo "Selected GPU ${GPU_ID:-1} ($uuid)"
fi
case "$action" in
  check|train)
    bash run.sh prepare
    exec bash run.sh "$action" ;;
  smoke)
    exec bash run.sh smoke ;;
  eval)
    [[ -f "$WORK/full/sft/complete.json" && -f "$WORK/full/baseline/run.json" ]] || {
      echo "Need a completed adapter and the matching baseline." >&2; exit 2; }
    bash run.sh tuned
    exec bash run.sh compare ;;
esac
