"""A checkpoint saved at the end of a stream, loaded in a fresh process with plain transformers, must answer as the
model that learned it.

    python verify_reload.py --out runs/stream_q08
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import sthiti  # noqa: E402
from sthiti.model import chat, generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "stream_q08"))
    args = ap.parse_args()
    with open(os.path.join(args.out, "final_answers.json")) as f:
        final = json.load(f)
    t0 = time.perf_counter()
    path = os.path.join(args.out, "model")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    load_s = time.perf_counter() - t0
    got = [
        o.strip().split("\n")[0].strip()
        for o in generate(model, tok, [chat(tok, q, None) for q in final["questions"]], 16, 128)
    ]
    same = sum(a == b for a, b in zip(got, final["answers"]))
    res = {
        "questions": len(got),
        "identical": round(same / len(got), 4),
        "load_seconds": round(load_s, 1),
        "facts": len(sthiti.facts(model)),
    }
    with open(os.path.join(args.out, "reload.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("RELOAD", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
