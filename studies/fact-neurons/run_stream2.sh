#!/bin/bash
# Continuous learning streams: 0.8B first (after its LoRA run), then 4B. 20 batches of 50 PopQA facts each.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod this queue first waited for run_q08.sh to finish.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KEDIT_DATA="$HERE/data" KEDIT_WORK="$HERE/work" KEDIT_SET=facts KEDIT_CODE="$HERE"
PY="${PY:-python}"
OUT="${OUT:-$HERE/runs}"
L="${LOGS:-$HERE/logs}"
mkdir -p "$OUT" "$L"
step() { local name=$1; shift; echo "START $name $(date -u +%T)"; "$@" > "$L/$name.log" 2>&1; local rc=$?; echo "END $name rc=$rc $(date -u +%T)"; }
cd "$HERE"
step stream_q08 env KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_FACTS=facts_popqa_q08.csv KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json $PY selfedit_stream.py --out "$OUT/stream_q08" --layer 5 --batches 20 --per 50 --steps 20 --lr_rel 0.1 --cap_rel 2.5 --extra --value_batch 32
step stream_4b env KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json $PY selfedit_stream.py --out "$OUT/stream_4b" --layer 6 --batches 20 --per 50 --steps 20 --lr_rel 0.1 --cap_rel 2.5 --extra --value_batch 16
echo "STREAM2_END_MARK $(date -u +%T)"
