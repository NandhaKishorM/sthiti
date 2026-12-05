#!/bin/bash
# Self-learning as a stream on the 4B (sentences in 20 batches of 50): self-edit and LoRA (the SEAL recipe), in parallel,
# once the 0.8B one-fact-at-a-time runs are done.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod this queue never started its two runs (its log is empty): the second half of run_fair.sh ran the same
# two commands and produced seal_selfedit_4b and seal_lora_4b. It waited for run_single.sh and run_lr2e5.sh.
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
(echo "START seal_selfedit $(date -u +%T)"; $PY selflearn_stream.py --out "$OUT/seal_selfedit_4b" --method selfedit --layer 6 --batches 20 --per 50 > "$L/seal_selfedit_4b.log" 2>&1; echo "END seal_selfedit rc=$? $(date -u +%T)") &
(echo "START seal_lora $(date -u +%T)"; $PY selflearn_stream.py --out "$OUT/seal_lora_4b" --method lora --batches 20 --per 50 > "$L/seal_lora_4b.log" 2>&1; echo "END seal_lora rc=$? $(date -u +%T)") &
wait
echo "SEAL_STREAM_END_MARK $(date -u +%T)"
