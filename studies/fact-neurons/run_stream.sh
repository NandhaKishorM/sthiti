#!/bin/bash
# The 4B stream (20 batches of 50 PopQA facts), after the cost sweep AND the 3-layer run have finished.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod this waited for run_cost.sh and for the 3-layer run's process. stream_s40_p4 then ran out of GPU memory
# (another run held 24 GB) and left no record; the streams reported come from run_stream2.sh.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KEDIT_DATA="$HERE/data" KEDIT_WORK="$HERE/work" KEDIT_SET=facts KEDIT_CODE="$HERE"
export KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json
PY="${PY:-python}"
OUT="${OUT:-$HERE/runs}"
L="${LOGS:-$HERE/logs}"
mkdir -p "$OUT" "$L"
step() { local name=$1; shift; echo "START $name $(date -u +%T)"; "$@" > "$L/$name.log" 2>&1; local rc=$?; echo "END $name rc=$rc $(date -u +%T)"; }
cd "$HERE"
step stream_s40_p4 $PY selfedit_stream.py --out "$OUT/stream_s40_p4" --batches 20 --per 50 --steps 40 --lr_rel 0.05 --cap_rel 2.5 --extra
echo "STREAM_QUEUE_END_MARK $(date -u +%T)"
