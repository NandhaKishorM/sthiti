# Reproduce

## Without a GPU (from `studies/lessons/`)

    pip install numpy torch pytest
    python -m pytest -q tests

checks the probe, the judge, the check and the lesson rule on synthetic data in a second.

## The run

One NVIDIA B200 (or any GPU with about 80 GB free), about 10 minutes of setup and 45 minutes for six rounds.

1. Clone this repository to `/workspace/sthiti` on the machine. The commands below run from `studies/lessons/`.
2. `bash scripts/setup_pod.sh`: keeps the machine's CUDA build of torch, installs transformers 5.25,
   flash-linear-attention 0.5.0 and this package, downloads Qwen3.8-27B (public, 52 GB) and runs the tests.
3. GPQA and HLE are gated on the Hugging Face Hub. Give a token to one download command on stdin, never to a file
   (see the end of `setup_pod.sh`); without it those two benchmarks are left out and the run still works.
4. `bash scripts/run_sthiti.sh` writes `results/sthiti/results.json`, `lessons.pt` and `run.log`.

The ablations in `docs/RESULTS.md` are flags: `--signal full --gate none --n_probe 600` (the stalling loop),
`--n_probe 600` (three lessons), `--where all` (every token), `--dir sep` (the separating direction).

GPU kernels are not bit-deterministic, so a rerun matches the record to within a few questions per benchmark and a
point or so per round.
