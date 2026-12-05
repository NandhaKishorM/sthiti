# Contributing

Thank you for helping. The most useful contributions are new evidence: a head-to-head with other ways of teaching a
model facts on the same streams, a standard lifelong benchmark, a second model family, many facts per subject, and a
fast path on CPU. Bug fixes and clearer documentation are welcome too.

## Pull requests

- One logical change per pull request.
- `python -m pytest -q tests` and `ruff check .` must pass; CI runs both on Python 3.10 to 3.13, builds the package,
  runs the first version's tests in `studies/lessons`, a secret scan, CodeQL and a check that the first version's
  figures still match its record.
- Recorded results are never edited. A new run goes in a new folder under the study's `results/` with its
  `results.json`, and the exact command and hardware in the pull request description. Claims in the docs must point to
  a run.
- Add a test for any change to the package (`sthiti/`). The tests use tiny models built in memory, so they need no
  download and no GPU.
- No secrets, tokens or personal data anywhere: not in code, logs, results or notebooks. Gated models and datasets
  take a token through the environment of one command, never a file.
- Contributions are under the Apache 2.0 license of this repository.

## Running

    pip install -e ".[test]"
    python -m pytest -q tests          # the package, on CPU, in seconds
    sthiti --help

The studies need one GPU; each study's README says how to run it.
