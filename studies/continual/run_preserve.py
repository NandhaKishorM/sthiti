"""Does a new fact disturb what the model knew about the same subject? With and without the preservation term.

    python run_preserve.py --preserve 0                 # the 2.1.0 behaviour
    python run_preserve.py --preserve 1 --weight 1.0    # 2.1.1, the default

Subjects Qwen3.5-0.8B already knows (PopQA facts it answers correctly, asked as sthiti asks) each get one new,
made-up fact, "What is the code name of {subject}?", learned one at a time with `sthiti.learn`. Then:

- taught: the new facts;
- same subject kept: the model's known question about each edited subject (held out: never used in the fit);
- other subjects kept: known questions about subjects that got nothing;
- unchanged replies: whether "Tell me about {subject}." (a preservation prompt) and "Describe {subject} in one
  sentence." (held out) begin exactly as before, and the same held-out prompt about subjects that got nothing, which
  is the noise floor: wider layers change bf16 rounding slightly even where the new neurons stay silent;
- leaks: how often the new code word turns up in those replies.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import sthiti  # noqa: E402
from sthiti.model import chat, generate, matches  # noqa: E402

CODE = ["Bluefin", "Kestrel", "Marigold", "Saltmarsh", "Ironwood", "Juniper", "Halcyon", "Cobalt", "Driftwood",
        "Lantern", "Quarry", "Sable", "Tamarind", "Umber", "Verdigris", "Wicket", "Yarrow", "Zephyr", "Amberly",
        "Brackish"]  # fmt: skip


def ask(model, tok, questions, n=16):
    out = generate(model, tok, [chat(tok, q, None) for q in questions], n, 128)
    return [o.strip().split("\n")[0].strip() for o in out]


def rate(xs):
    xs = list(xs)
    return round(sum(map(bool, xs)) / max(1, len(xs)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "preserve"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--preserve", type=int, default=1)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--context", type=int, default=0, help="1: keep what the model says knowing the fact")
    args = ap.parse_args()
    tag = ("w%g" % args.weight if args.preserve else "off") + ("" if args.steps == 20 else "_s%d" % args.steps)
    tag += "_ctx" if args.context else ""
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    with open(os.path.join(ROOT, "studies", "fact-neurons", "data", "known_popqa_q08.json")) as f:
        pool = [k for k in json.load(f) if k["subject"].lower() in k["question"].lower()]
    seen, uniq = set(), []
    for k in pool:  # one known fact per subject
        if k["subject"] not in seen:
            seen.add(k["subject"])
            uniq.append(k)
    base = ask(model, tok, [k["question"] for k in uniq])
    known = [k for k, a in zip(uniq, base) if matches(a, [k["answer"]])]
    edited, others = known[: args.n], known[args.n : 2 * args.n]
    code = [CODE[i % len(CODE)] for i in range(len(edited))]
    tell = ["Tell me about %s." % k["subject"] for k in edited]
    describe = ["Describe %s in one sentence." % k["subject"] for k in edited]
    control = ["Describe %s in one sentence." % k["subject"] for k in others]
    before = {n: ask(model, tok, qs, 24) for n, qs in (("tell", tell), ("describe", describe), ("control", control))}

    t0, out = time.perf_counter(), []
    for i, k in enumerate(edited):
        item = {"question": "What is the code name of %s?" % k["subject"], "answer": code[i], "subject": k["subject"]}
        out += sthiti.learn(
            model,
            tok,
            item,
            preserve=bool(args.preserve),
            preserve_weight=args.weight,
            steps=args.steps,
            preserve_context=bool(args.context),
            cache_dir=os.path.join(args.out, "cache"),
        )
        if (i + 1) % 50 == 0:
            print("%d facts, %.2f s per fact" % (i + 1, (time.perf_counter() - t0) / (i + 1)), flush=True)
    secs = (time.perf_counter() - t0) / len(edited)

    taught = ask(model, tok, ["What is the code name of %s?" % k["subject"] for k in edited])
    same = ask(model, tok, [k["question"] for k in edited])
    other = ask(model, tok, [k["question"] for k in others])
    after = {n: ask(model, tok, qs, 24) for n, qs in (("tell", tell), ("describe", describe), ("control", control))}
    rec = {
        "args": vars(args),
        "subjects_known_before": len(known),
        "edited": len(edited),
        "taught": rate(matches(a, [c]) for a, c in zip(taught, code)),
        "same_subject_kept": rate(matches(a, [k["answer"]]) for a, k in zip(same, edited)),
        "other_subjects_kept": rate(matches(a, [k["answer"]]) for a, k in zip(other, others)),
        "tell_unchanged": rate(a == b for a, b in zip(after["tell"], before["tell"])),
        "describe_unchanged": rate(a == b for a, b in zip(after["describe"], before["describe"])),
        "control_unchanged": rate(a == b for a, b in zip(after["control"], before["control"])),
        "code_in_known_answer": rate(c.lower() in a.lower() for a, c in zip(same, code)),
        "code_in_tell": rate(c.lower() in a.lower() for a, c in zip(after["tell"], code)),
        "code_in_describe": rate(c.lower() in a.lower() for a, c in zip(after["describe"], code)),
        "written": sum(r.written for r in out),
        "seconds_per_fact": round(secs, 3),
        "examples": [{"subject": k["subject"], "code": c, "taught_reply": t, "known_question": k["question"],
                      "known_answer": k["answer"], "known_reply": s, "describe_before": b, "describe_after": a}
                     for k, c, t, s, b, a in list(zip(edited, code, taught, same, before["describe"],
                                                      after["describe"]))[:12]],
    }  # fmt: skip
    with open(os.path.join(args.out, "results_%s.json" % tag), "w") as f:
        json.dump(rec, f, indent=1)
    print("PRESERVE_DONE", tag, json.dumps({k: v for k, v in rec.items() if k not in ("examples", "args")}), flush=True)


if __name__ == "__main__":
    main()
