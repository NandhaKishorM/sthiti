#!/bin/bash
# Why LoRA stops being able to teach itself: rerun its first 7 batches recording where study questions are lost.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KEDIT_DATA="$HERE/data" KEDIT_WORK="$HERE/work" KEDIT_SET=facts KEDIT_CODE="$HERE"
export KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json
PY="${PY:-python}"
OUT="${OUT:-$HERE/runs}"
L="${LOGS:-$HERE/logs}"
mkdir -p "$OUT" "$L"
cd "$HERE"
echo "START seal_lora_diag $(date -u +%T)"
$PY selflearn_stream.py --out "$OUT/seal_lora_4b_diag" --method lora --batches 7 --per 50 --wiki_every 100 > "$L/seal_lora_4b_diag.log" 2>&1
echo "END seal_lora_diag rc=$? $(date -u +%T)"
