#!/bin/bash
# Equal input, one fact at a time on the 0.8B: LoRA given the self-edit's phrasings; the self-edit given only the
# single question. Then the self-learning streams on the 4B (self-edit and LoRA in parallel).
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod this queue first waited for run_single.sh and run_lr2e5.sh to finish. Its second half produced
# seal_selfedit_4b and seal_lora_4b (run_seal_stream.sh, written first for the same two runs, never started them).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KEDIT_DATA="$HERE/data" KEDIT_WORK="$HERE/work" KEDIT_SET=facts KEDIT_CODE="$HERE"
PY="${PY:-python}"
OUT="${OUT:-$HERE/runs}"
L="${LOGS:-$HERE/logs}"
mkdir -p "$OUT" "$L"
cd "$HERE"
Q08="KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_FACTS=facts_popqa_q08.csv KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json"
(echo "START fair_lora_phr $(date -u +%T)"; env $Q08 $PY lora_stream.py --out "$OUT/fair_lora_phr_q08" --batches 1000 --per 1 --epochs 10 --lr 2e-5 --phrasings --eval_every 100 --wiki_every 500 > "$L/fair_lora_phr_q08.log" 2>&1; echo "END fair_lora_phr rc=$? $(date -u +%T)") &
(echo "START fair_se_single $(date -u +%T)"; env $Q08 $PY selfedit_stream.py --out "$OUT/fair_se_single_q08" --layer 5 --batches 1000 --per 1 --steps 20 --lr_rel 0.1 --cap_rel 2.5 --value_batch 1 --no_check --eval_every 100 --wiki_every 500 > "$L/fair_se_single_q08.log" 2>&1; echo "END fair_se_single rc=$? $(date -u +%T)") &
wait
echo "FAIR_END_MARK $(date -u +%T)"
B4="KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json"
(echo "START seal_selfedit $(date -u +%T)"; env $B4 $PY selflearn_stream.py --out "$OUT/seal_selfedit_4b" --method selfedit --layer 6 --batches 20 --per 50 > "$L/seal_selfedit_4b.log" 2>&1; echo "END seal_selfedit rc=$? $(date -u +%T)") &
(echo "START seal_lora $(date -u +%T)"; env $B4 $PY selflearn_stream.py --out "$OUT/seal_lora_4b" --method lora --batches 20 --per 50 > "$L/seal_lora_4b.log" 2>&1; echo "END seal_lora rc=$? $(date -u +%T)") &
wait
echo "SEAL_STREAM_END_MARK $(date -u +%T)"
