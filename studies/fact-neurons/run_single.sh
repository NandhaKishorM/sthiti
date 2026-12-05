#!/bin/bash
# One fact at a time (ground-truth question and answer), 1,000 in a row, on the 0.8B: self-edit and LoRA in parallel.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod lora_single and lora_single_replay were stopped by hand, at 600 and 200 facts.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KEDIT_DATA="$HERE/data" KEDIT_WORK="$HERE/work" KEDIT_SET=facts KEDIT_CODE="$HERE"
export KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_FACTS=facts_popqa_q08.csv KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json
PY="${PY:-python}"
OUT="${OUT:-$HERE/runs}"
L="${LOGS:-$HERE/logs}"
mkdir -p "$OUT" "$L"
cd "$HERE"
(echo "START se_single $(date -u +%T)"; $PY selfedit_stream.py --out "$OUT/se_single_q08" --layer 5 --batches 1000 --per 1 --steps 20 --lr_rel 0.1 --cap_rel 2.5 --extra --value_batch 1 --eval_every 100 --wiki_every 500 > "$L/se_single_q08.log" 2>&1; echo "END se_single rc=$? $(date -u +%T)") &
(echo "START lora_single $(date -u +%T)"; $PY lora_stream.py --out "$OUT/lora_single_q08" --batches 1000 --per 1 --epochs 10 --eval_every 100 --wiki_every 500 > "$L/lora_single_q08.log" 2>&1; echo "END lora_single rc=$? $(date -u +%T)"; echo "START lora_single_replay $(date -u +%T)"; $PY lora_stream.py --out "$OUT/lora_single_replay_q08" --batches 1000 --per 1 --epochs 10 --replay 4 --eval_every 100 --wiki_every 500 > "$L/lora_single_replay_q08.log" 2>&1; echo "END lora_single_replay rc=$? $(date -u +%T)") &
wait
echo "SINGLE_END_MARK $(date -u +%T)"
