#!/bin/bash
# LoRA on the same single sentences: raw text and the model's own study questions; 0.8B then 4B.
# Public copy of a queue that ran on a rented GPU: every /workspace path is now relative to this folder, and a wait
# for another queue (they shared one GPU) is removed where noted. PY, OUT (default runs/) and LOGS (default logs/)
# can be set from outside.
# On the pod the 0.8B runs waited for selflearn_q08 and the 4B runs for selflearn_4b (run_selflearn.sh), for the GPU.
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
Q08="KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_FACTS=facts_popqa_q08.csv KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json"
step sl_lora_text_q08 env $Q08 $PY selflearn_lora.py --out "$OUT/sl_lora_text_q08" --n 200 --mode text
step sl_lora_qa_q08 env $Q08 $PY selflearn_lora.py --out "$OUT/sl_lora_qa_q08" --n 200 --mode qa
B4="KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json"
step sl_lora_text_4b env $B4 $PY selflearn_lora.py --out "$OUT/sl_lora_text_4b" --n 200 --mode text
step sl_lora_qa_4b env $B4 $PY selflearn_lora.py --out "$OUT/sl_lora_qa_4b" --n 200 --mode qa
echo "SL_LORA_END_MARK $(date -u +%T)"
