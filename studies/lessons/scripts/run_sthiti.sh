#!/bin/bash
# The run behind the README's table: six rounds, the world doubling from 384 new questions, lessons at layer 46,
# a 2,400-question check set. About 45 minutes on one B200.
cd /workspace/sthiti/studies/lessons
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
mkdir -p results/sthiti
python3 -m sthiti_v1.run --out results/sthiti "$@" 2>&1 | tee results/sthiti/run.log
