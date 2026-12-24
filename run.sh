#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
action=${1:-help}
python_bin=${PYTHON:-python3}
corpus=${CORPUS:-data/proact_bench.json}
work=${WORK:-work}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
device=${DEVICE:-cuda}
dtype=${DTYPE:-bfloat16}

case "$action" in
  test) exec "$python_bin" -B -m unittest discover -s tests -v ;;
  smoke|prepare|baseline|check|train|tuned|compare|all) ;;
  *) echo "Usage: MODEL=/path/to/local/Qwen bash run.sh {test|smoke|prepare|baseline|check|train|tuned|compare|all}" >&2; exit 2 ;;
esac
if [[ "$action" != prepare && "$action" != compare && -z "${MODEL:-}" ]]; then
  echo 'Set MODEL to a local Qwen2.5-7B-Instruct directory.' >&2
  exit 2
fi
split=eval
sample=()
training=()
if [[ "$action" == smoke ]]; then
  work="$work/smoke"
  sample=(--train-roots 16 --dev-roots 4 --eval-roots 3)
  split=dev
  training=(--steps 2 --accumulation 1 --batch 1 --save-steps 1)
else
  work="$work/full"
  training=(--batch "${TRAIN_BATCH:-2}" --accumulation "${ACCUMULATION:-16}")
  training+=(--save-steps "${SAVE_STEPS:-500}" --epochs "${EPOCHS:-3}")
fi
training+=(--lr "${LR:-2e-4}" --cutoff "${CUTOFF:-4096}" --rank "${LORA_RANK:-16}"
           --alpha "${LORA_ALPHA:-32}" --dropout "${LORA_DROPOUT:-0.1}")
if [[ "$action" == check ]]; then training+=(--prepare-only); fi
if [[ "${FLASH:-0}" == 1 ]]; then training+=(--flash); fi
data="$work/data"
mkdir -p "$work/logs"
# Keep training excerpts and prediction outputs on this machine.
run_proact() {
  "$python_bin" -B -m proact "$@" 2>&1 | tee -a "$work/logs/$action.log"
}
prepare_data() {
  if [[ -f "$data/manifest.json" ]]; then
    "$python_bin" - "$data" "$corpus" "$split" <<'PY'
import sys
from pathlib import Path
from proact.io import fingerprint, read_json
directory, corpus, split = sys.argv[1:]
m = read_json(Path(directory) / "manifest.json")
if m["corpus_sha256"] != fingerprint(Path(corpus)):
    raise SystemExit("Input file changed. Select a new WORK directory.")
if split == "eval" and not m.get("full_split"):
    raise SystemExit("This directory contains a subset. Select a new WORK.")
if split == "dev" and m["roots"] != {"train":16,"dev":4,"eval":3}:
    raise SystemExit("Unexpected smoke subset. Select a new WORK.")
print("Using prepared data:", m["states"])
PY
  elif [[ "$split" == dev ]]; then
    run_proact prepare --input "$corpus" --out "$data" "${sample[@]}"
  else
    run_proact prepare --input "$corpus" --out "$data"
  fi
}
run_prediction() {
  local name="$1"
  shift
  run_proact predict --model "$MODEL" --device "$device" --dtype "$dtype" \
    --data "$data" --split "$split" --out "$work/$name" \
    --batch "${PREDICT_BATCH:-4}" --max-new-tokens "${MAX_NEW_TOKENS:-256}" "$@"
}
train_adapter() {
  run_proact train --data "$data" --model "$MODEL" --out "$work/sft" \
    --device "$device" --dtype "$dtype" "${training[@]}"
}
compare_runs() {
  run_proact compare --data "$data" --split "$split" \
    --baseline "$work/baseline" --tuned "$work/tuned"
}
case "$action" in
  prepare) prepare_data ;;
  baseline) run_prediction baseline ;;
  check|train) train_adapter ;;
  tuned) run_prediction tuned --adapter "$work/sft/adapter" ;;
  compare) compare_runs ;;
  smoke|all)
    prepare_data
    run_prediction baseline
    train_adapter
    run_prediction tuned --adapter "$work/sft/adapter"
    compare_runs
    ;;
esac
