#!/bin/bash
# LoRA as continuous learning on the 0.8B stream: no replay, then 16 earlier facts replayed per step.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KEDIT_DATA="$HERE/data" KEDIT_WORK="$HERE/work" KEDIT_SET=facts KEDIT_CODE="$HERE"
export KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_FACTS=facts_popqa_q08.csv KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json
PY="${PY:-python}"
OUT="${OUT:-$HERE/runs}"
L="${LOGS:-$HERE/logs}"
mkdir -p "$OUT" "$L"
step() { local name=$1; shift; echo "START $name $(date -u +%T)"; "$@" > "$L/$name.log" 2>&1; local rc=$?; echo "END $name rc=$rc $(date -u +%T)"; }
cd "$HERE"
step lora_stream_q08 $PY lora_stream.py --out "$OUT/lora_stream_q08" --batches 20 --per 50 --epochs 10
step lora_stream_q08_replay $PY lora_stream.py --out "$OUT/lora_stream_q08_replay" --batches 20 --per 50 --epochs 10 --replay 16
echo "LORA_STREAM_END_MARK $(date -u +%T)"
