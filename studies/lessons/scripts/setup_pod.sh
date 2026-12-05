#!/bin/bash
# Prepare a GPU machine (one B200, or any GPU with ~80 GB free) for the Sthiti run.
# Clone the repository to /workspace/sthiti first. On RunPod pods without a separate volume the disk is erased on
# every stop, so run this after each start.
set -e
cd /workspace/sthiti/studies/lessons
export HF_HOME=/workspace/hf
# keep the image's CUDA build of torch: a newer torch from PyPI may not match the driver
echo "torch==$(python3 -c 'import torch; print(torch.__version__)')" > /tmp/constraints.txt
python3 -m pip install -q --break-system-packages -c /tmp/constraints.txt huggingface_hub hf_xet
# a distribution-installed cryptography cannot be uninstalled by pip; some dependencies need a newer one beside it
python3 -m pip install -q --break-system-packages --ignore-installed "cryptography>=42"
# Qwen3.8-27B's linear-attention layers run fast with flash-linear-attention; 0.6.0 needs a newer Triton than
# torch 2.8 ships, 0.5.0 works forward and backward
python3 -m pip install -q --break-system-packages -c /tmp/constraints.txt "transformers==5.25.0" accelerate \
    safetensors datasets pytest "fla-core==0.5.0" "flash-linear-attention==0.5.0"
python3 -m pip install -q --break-system-packages -c /tmp/constraints.txt numpy  # the v1 code runs from this folder
python3 -c "from huggingface_hub import snapshot_download; print('model at', snapshot_download('Qwen/Qwen3.8-27B'))"
python3 -m pytest -q tests
# GPQA and HLE are gated. Give a token to ONE command on stdin and never write it to a file, for example
#   read -r HF_TOKEN; export HF_TOKEN; python3 -c "from sthiti_v1.worlds import benchmark_rows; print(len(benchmark_rows()))"
# then run with HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 (scripts/run_sthiti.sh does).
