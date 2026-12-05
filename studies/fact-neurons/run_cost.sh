#!/bin/bash
# Cost against accuracy, 200 PopQA facts at layer 6: fewer value steps and fewer phrasings per fact.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod cost_s40_p4 was stopped after 40 seconds and left no record; 40 steps x 4 phrasings is measured on all
# 1,000 facts by popqa_L6_v2 (run_v2.sh).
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
step cost_s10_p2 $PY selfedit_facts.py --out "$OUT/cost_s10_p2" --layer 6 --n 200 --steps 10 --lr_rel 0.15 --cap_rel 2.5 --batch 16
step cost_s20_p2 $PY selfedit_facts.py --out "$OUT/cost_s20_p2" --layer 6 --n 200 --steps 20 --lr_rel 0.1 --cap_rel 2.5 --batch 16
step cost_s10_p4 $PY selfedit_facts.py --out "$OUT/cost_s10_p4" --layer 6 --n 200 --steps 10 --lr_rel 0.15 --cap_rel 2.5 --batch 16 --extra
step cost_s20_p4 $PY selfedit_facts.py --out "$OUT/cost_s20_p4" --layer 6 --n 200 --steps 20 --lr_rel 0.1 --cap_rel 2.5 --batch 16 --extra
step cost_s40_p4 $PY selfedit_facts.py --out "$OUT/cost_s40_p4" --layer 6 --n 200 --steps 40 --lr_rel 0.05 --cap_rel 2.5 --batch 16 --extra
echo "COST_QUEUE_END_MARK $(date -u +%T)"
