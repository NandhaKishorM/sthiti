# Contributing

Thank you for helping. The most useful contributions are new evidence: a second model, other subjects, the
every-token version of a lesson (`--where all`), learning across many subjects at once, and head-to-head comparisons
with other methods. Bug fixes and clearer documentation are welcome too.

## Pull requests

- One logical change per pull request.
- `python -m pytest -q tests` and `ruff check .` must pass; CI runs both on Python 3.10 to 3.13, plus a secret scan,
  CodeQL and a check that the README figures still match the record.
- Recorded results are never edited. A new run goes in a new folder under `results/` with its `results.json`, its
  log, and the exact command and hardware in the pull request description. Claims in the docs must point to a run.
- Add a test for any change to `sthiti/probe.py`, `sthiti/judge.py` or `sthiti/lessons.py`.
- No secrets, tokens or personal data anywhere: not in code, logs, results or notebooks. Gated datasets (GPQA, HLE)
  take a token through the environment of one command, never a file.
- Contributions are under the Apache 2.0 license of this repository.

## Running

    pip install -e .
    python -m pytest -q tests          # no GPU
    python -m sthiti.run --help        # the full run needs one large GPU, see docs/REPRODUCE.md
