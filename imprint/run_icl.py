"""Baseline: the facts in the prompt (in-context learning), to set beside Imprint.

    python run_icl.py --out results/icl --n_eval 300

(a) oracle: the right fact is placed in an earlier turn before each question (the best case: someone
    already knows which fact the question needs)
(b) all facts: every fact, as a sentence, in the system prompt before every question (what a deployment
    without retrieval would have to do)
Both are scored on the held-out wording and on real-fact questions, with tokens and seconds per question.
"""

from __future__ import annotations

import argparse
import os
import time

import common as C
import torch

STATEMENT = {
    "hq": "{s} is headquartered in {o}.",
    "born": "{s} was born in {o}.",
    "job": "{s} works as a {o}.",
    "lang": "The native language of {s} is {o}.",
    "year": "{s} was founded in {o}.",
    "instr": "{s} plays the {o}.",
    "sport": "{s} plays {o} professionally.",
    "maker": "The {s} is made by {o}.",
}


def sentence(f):
    t = STATEMENT[f["relation"]].format(s=f["subject"], o=f["answer"])
    return t[0].upper() + t[1:]


@torch.no_grad()
def answer(model, tok, prompts, batch):
    tok.padding_side = "left"
    out, tokens = [], 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s : s + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        tokens += int(enc["attention_mask"].sum())
        g = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [tok.decode(r[enc["input_ids"].shape[1] :], skip_special_tokens=True).strip().split("\n")[0] for r in g]
    torch.cuda.synchronize()
    return out, tokens / len(prompts), (time.perf_counter() - t0) / len(prompts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.WORK, "results", "icl"))
    ap.add_argument("--n_eval", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, tok = C.load_model()
    fs = C.facts()
    pl = C.pools()
    ev = fs[: args.n_eval]
    real = pl["same_rel_test"] + pl["other_rel_test"]
    rec = {"n_facts": len(fs), "n_eval": len(ev)}

    def plain(q):
        return C.chat(tok, q)

    def oracle(f, q):
        return tok.apply_chat_template(
            [
                {"role": "system", "content": C.SYSTEM},
                {"role": "user", "content": f["question"]},
                {"role": "assistant", "content": f["answer"]},
                {"role": "user", "content": q},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    memo = " ".join(sentence(f) for f in fs)

    def allfacts(q):
        return tok.apply_chat_template(
            [{"role": "system", "content": C.SYSTEM + "\n\nFacts:\n" + memo}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    base_real, t_real, s_real = answer(model, tok, [plain(it["question"]) for it in real], 96)
    base_ok = [C.matches(a, it["refs"]) for a, it in zip(base_real, real)]
    base_q, t_q, s_q = answer(model, tok, [plain(f["test_question"]) for f in ev], 96)
    rec["plain"] = {
        "held_out": round(sum(C.matches(a, [f["answer"]]) for a, f in zip(base_q, ev)) / len(ev), 4),
        "tokens_per_question": round(t_q, 1),
        "seconds_per_question": round(s_q, 4),
    }
    C.log("plain", rec["plain"])
    a, t, s = answer(model, tok, [oracle(f, f["test_question"]) for f in ev], 96)
    rec["oracle_fact_in_context"] = {
        "held_out": round(sum(C.matches(x, [f["answer"]]) for x, f in zip(a, ev)) / len(ev), 4),
        "tokens_per_question": round(t, 1),
        "seconds_per_question": round(s, 4),
    }
    C.log("oracle", rec["oracle_fact_in_context"])
    C.save_json(rec, os.path.join(args.out, "results.json"))
    a, t, s = answer(model, tok, [allfacts(f["test_question"]) for f in ev], 4)
    rec["all_facts_in_prompt"] = {
        "held_out": round(sum(C.matches(x, [f["answer"]]) for x, f in zip(a, ev)) / len(ev), 4),
        "tokens_per_question": round(t, 1),
        "seconds_per_question": round(s, 4),
    }
    C.log("all facts", rec["all_facts_in_prompt"])
    C.save_json(rec, os.path.join(args.out, "results.json"))
    ra, t, s = answer(model, tok, [allfacts(it["question"]) for it in real], 4)
    kept = [C.matches(x, it["refs"]) for x, it, ok in zip(ra, real, base_ok) if ok]
    rec["all_facts_in_prompt"]["real_facts_kept"] = round(sum(kept) / max(1, len(kept)), 4)
    C.log("all facts, real facts kept", rec["all_facts_in_prompt"]["real_facts_kept"])
    C.save_json(rec, os.path.join(args.out, "results.json"))
    print("ICL_RUN_FINISHED", flush=True)


if __name__ == "__main__":
    main()
