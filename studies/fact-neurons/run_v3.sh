#!/bin/bash
# After round 2: the multi-layer self-edit (each fact written at 3 and at 5 layers, values fitted together).
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod this queue first waited for run_v2.sh to finish. multi_4to12 never started and left no record.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
export KEDIT_DATA="$HERE/data" KEDIT_WORK="$HERE/work" KEDIT_SET=facts KEDIT_CODE="$HERE"
export KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json
PY="${PY:-python}"
OUT="${OUT:-$HERE/runs}"
L="${LOGS:-$HERE/logs}"
mkdir -p "$OUT" "$L"
step() { local name=$1; shift; echo "START $name $(date -u +%T)"; "$@" > "$L/$name.log" 2>&1; local rc=$?; echo "END $name rc=$rc $(date -u +%T)"; }
cd "$HERE"
step multi_468 $PY selfedit_multi.py --out "$OUT/popqa_multi_468" --layers 4,6,8
step multi_4to12 $PY selfedit_multi.py --out "$OUT/popqa_multi_4to12" --layers 4,6,8,10,12
echo "QUEUE_V3_END_MARK $(date -u +%T)"
