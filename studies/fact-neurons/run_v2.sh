#!/bin/bash
# Knowledge self-edit, round 2: stronger value fit, more phrasings per relation, two layers.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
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
step sefacts_L6_v2 $PY selfedit_facts.py --out "$OUT/popqa_L6_v2" --layer 6 --steps 40 --cap_rel 2.5 --extra --batch 16
step sefacts_L10_v2 $PY selfedit_facts.py --out "$OUT/popqa_L10_v2" --layer 10 --steps 40 --cap_rel 2.5 --extra --batch 16
echo "QUEUE_V2_END_MARK $(date -u +%T)"
