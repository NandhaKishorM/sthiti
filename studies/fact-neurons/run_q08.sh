#!/bin/bash
# Qwen3.5-0.8B: its own PopQA new-knowledge set, the layer choice, LoRA for comparison.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod this queue first waited for run_cost.sh to finish.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KEDIT_DATA="$HERE/data" KEDIT_WORK="$HERE/work" KEDIT_SET=facts KEDIT_CODE="$HERE"
export KEDIT_MODEL=Qwen/Qwen3.5-0.8B
PY="${PY:-python}"
OUT="${OUT:-$HERE/runs}"
L="${LOGS:-$HERE/logs}"
mkdir -p "$OUT" "$L"
step() { local name=$1; shift; echo "START $name $(date -u +%T)"; "$@" > "$L/$name.log" 2>&1; local rc=$?; echo "END $name rc=$rc $(date -u +%T)"; }
cd "$HERE"
# data/*_popqa_q08.* are the files this step wrote on the pod. It reads the CounterFact pools (pools.json, the default
# at the time) and overwrites those files, so it runs only with REBUILD_DATA=1.
if [ "${REBUILD_DATA:-0}" = 1 ]; then
  step q08_build env KEDIT_POOLS=pools.json $PY popqa_build.py --n 1000 --tag q08
fi
export KEDIT_FACTS=facts_popqa_q08.csv KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json
for ly in 3 5 7; do
  step q08_L$ly $PY selfedit_facts.py --out "$OUT/q08_L$ly" --layer $ly --n 200 --steps 20 --lr_rel 0.1 --cap_rel 2.5 --batch 32 --extra
done
# On the pod run_lora.py ran from another folder; it is bundled here.
step q08_lora $PY run_lora.py --out "$OUT/q08_lora" --check_every 2
echo "Q08_QUEUE_END_MARK $(date -u +%T)"
