#!/bin/bash
# LoRA one fact at a time at a 10x lower learning rate, once the 4B LoRA runs have freed the GPU.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod this waited for run_selflearn_lora.sh to finish. It ran lora_stream_lr.py, a copy of lora_stream.py
# taken before the --phrasings option existed (its record has no phrasings key; the option is off by default), and
# it was stopped by hand at 600 facts.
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
echo "START lora_single_lr2e5 $(date -u +%T)"
$PY lora_stream.py --out "$OUT/lora_single_lr2e5_q08" --batches 1000 --per 1 --epochs 10 --lr 2e-5 --eval_every 100 --wiki_every 500 > "$L/lora_single_lr2e5_q08.log" 2>&1
echo "END lora_single_lr2e5 rc=$? $(date -u +%T)"
