"""A stream checkpoint, before and after forgetting the subjects that are common words.

    python check_common_words.py runs/stream_q08

WikiBigEdit has rows whose subject field is a question word ("What", "In", "Who"). Before 2.1.1 sthiti learned them,
and their neurons fired at the start of every question beginning with that word. This loads a stream's checkpoint
with plain transformers, asks the stream's locality questions, forgets every learned subject that is a common word,
and asks again. If those subjects caused the drop, the locality numbers come back.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from run_stream import ask, load  # noqa: E402

import sthiti  # noqa: E402
from sthiti.model import matches  # noqa: E402

COMMON = {"what", "who", "whom", "which", "where", "when", "why", "how", "in", "on", "at", "by", "for", "of",
          "to", "from", "with", "the", "a", "an", "and", "or", "is", "was", "are", "were", "it", "its", "this",
          "that"}  # fmt: skip


def measure(model, tok, loc):
    now = ask(model, tok, [x["q"] for x in loc])
    return {
        "locality_kept": round(sum(matches(a, [x["a"]]) for a, x in zip(now, loc)) / len(loc), 4),
        "locality_unchanged": round(sum(a == x["base"] for a, x in zip(now, loc)) / len(loc), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="a stream's folder, with model/ and locality.json")
    args = ap.parse_args()
    with open(os.path.join(args.run, "locality.json")) as f:
        loc = json.load(f)
    model, tok = load(os.path.join(args.run, "model"))
    rec = {"facts_learned": model.config.sthiti["progress"], "before": measure(model, tok, loc)}
    common = sorted({f["subject"] for f in sthiti.facts(model) if f["subject"].strip().lower() in COMMON})
    rec["forgotten"] = common
    for s in common:
        sthiti.forget(model, tok, s)
    rec["after"] = measure(model, tok, loc)
    print("COMMON_DONE", json.dumps(rec), flush=True)
    with open(os.path.join(args.run, "common_words.json"), "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
