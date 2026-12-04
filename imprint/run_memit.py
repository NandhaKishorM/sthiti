"""Arm E: write the 1,000 facts into Qwen3.5-4B's weights in closed form, keep the edit only if the check passes.

    python run_memit.py --out results/memit

Steps, each timed:
  0. the original model answers the check and test sets (cycle 0, scored inside this run)
  1. second moment of ordinary text at the edit layers (once per model, cached on disk)
  2. targets: one vector per fact (the only part that grows with the number of facts)
  3. candidate solves (MEMIT at a few strengths, AlphaEdit at a few null-space sizes); each is checked:
     the answers to the check wording of the new facts and to real-fact check questions are scored,
     and the candidate is kept only if it fixes clearly more than it breaks (sign test) and does not
     clearly hurt the real facts on their own
  4. the best kept candidate is scored on the test wording and the test real facts it never saw,
     as an exact fp32 delta and baked into the bf16 weights
"""

from __future__ import annotations

import argparse
import json
import os

import common as C
import torch
from memit import Editor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.WORK, "results", "edit"))
    ap.add_argument("--layers", default="4,5,6,7,8")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--stats_tokens", type=int, default=2_000_000)
    ap.add_argument("--memit_lams", default="2000,10000,50000")
    ap.add_argument("--alpha_rels", default="0.001,0.01")
    ap.add_argument("--alpha_mu", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0, help="first N facts only (debugging)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"arm": "edit", "args": vars(args), "env": C.env_info(), "phases": {}, "candidates": []}

    torch.backends.cuda.matmul.allow_tf32 = True
    with C.Phase("load", rec["phases"]):
        model, tok = C.load_model()
    fs = C.facts()
    if args.limit:
        fs = fs[: args.limit]
    pl = C.pools()
    check_sets, test_sets = C.item_sets(fs, pl, "check"), C.item_sets(fs, pl, "test")

    # 0. the original model, scored in this run
    with C.Phase("base_eval", rec["phases"]):
        base_check = C.answer_sets(model, tok, check_sets)
        base_test = C.answer_sets(model, tok, test_sets)
        base_general = C.general(model, tok)
    rec["base"] = {"check": C.summarize(base_check), "test": C.summarize(base_test), "general": base_general}
    C.log("base", json.dumps(rec["base"]))
    C.save_json(rec, os.path.join(args.out, "results.json"))

    ed = Editor(model, tok, layers=[int(x) for x in args.layers.split(",")], work=C.WORK)
    with C.Phase("text_stats", rec["phases"]):
        rec["text_stats"] = ed.text_stats(n_tokens=args.stats_tokens)
    alpha_rels = [float(x) for x in args.alpha_rels.split(",") if x]
    rec["null_space_dims"] = {}
    with C.Phase("targets", rec["phases"]):
        tg = ed.targets(fs, steps=args.steps)
    rec["targets"] = {k: v for k, v in tg.items() if k != "Z"}
    C.log("targets", rec["targets"])

    cands = [("memit", {"lam": float(x)}) for x in args.memit_lams.split(",") if x]
    cands += [("alpha", {"rel": r, "mu": args.alpha_mu}) for r in alpha_rels]
    best, best_deltas = None, None
    for method, kw in cands:
        name = method + "_" + "_".join("%s%g" % kv for kv in kw.items())
        ph = {}
        if method == "alpha":
            with C.Phase("null_space", ph):
                rec["null_space_dims"][name] = ed.null_space(kw["rel"])
        with C.Phase("solve", ph):
            sol = ed.solve(fs, tg["Z"], method=method, lam=kw.get("lam", 1e4), mu=kw.get("mu", 10.0))
        ed.attach(sol["deltas"])
        with C.Phase("check", ph):
            after = C.answer_sets(model, tok, check_sets)
        ed.detach()
        verdict = C.check_verdict(base_check, after)
        cand = {
            "name": name,
            "method": method,
            **kw,
            "phases": ph,
            "solve_timing": sol["timing"],
            "relative_norm": sol["relative_norm"],
            "check": C.summarize(after, base_check),
            "verdict": verdict,
        }
        rec["candidates"].append(cand)
        C.log(
            "candidate",
            name,
            "kept" if verdict["kept"] else "NOT kept",
            json.dumps(verdict["all"]),
            "facts_check",
            cand["check"]["facts_check"],
        )
        score = verdict["all"]["fixed"] - verdict["all"]["broken"]
        if verdict["kept"] and (best is None or score > best[0]):
            best, best_deltas = (score, cand), {ly: D.detach().clone() for ly, D in sol["deltas"].items()}
        C.save_json(rec, os.path.join(args.out, "results.json"))
        del sol
        torch.cuda.empty_cache()

    if best is None:
        rec["chosen"] = None
        C.log("no candidate passed the check; nothing is kept")
        C.save_json(rec, os.path.join(args.out, "results.json"))
        return
    rec["chosen"] = best[1]["name"]
    if best[1]["method"] == "alpha":
        ed.null_space(best[1]["rel"])
    C.log("chosen", rec["chosen"])

    # 4. final scores on what neither the edit nor the check ever saw
    ed.attach(best_deltas)
    with C.Phase("test_eval", rec["phases"]):
        after_test = C.answer_sets(model, tok, test_sets)
        gen = C.general(model, tok)
    ed.detach()
    rec["final"] = {"test": C.summarize(after_test, base_test), "general": gen}
    old = ed.bake(best_deltas)
    with C.Phase("test_eval_baked", rec["phases"]):
        baked = C.answer_sets(model, tok, test_sets)
        gen_b = C.general(model, tok)
    ed.unbake(old)
    rec["final_baked_bf16"] = {"test": C.summarize(baked, base_test), "general": gen_b}
    changed = sum(int(D.numel()) for D in best_deltas.values())
    total = sum(p.numel() for p in model.parameters())
    rec["size"] = {
        "weights_changed": changed,
        "share_of_model": round(changed / total, 6),
        "patch_mb_fp16": round(changed * 2 / 1e6, 1),
    }
    torch.save({ly: D.half().cpu() for ly, D in best_deltas.items()}, os.path.join(args.out, "patch_fp16.pt"))
    with open(os.path.join(args.out, "answers.json"), "w") as f:
        json.dump({"base_test": base_test, "edit_test": after_test, "edit_baked_test": baked}, f)
    C.log("final", json.dumps(rec["final"]))
    C.log("final baked", json.dumps(rec["final_baked_bf16"]))
    C.save_json(rec, os.path.join(args.out, "results.json"))
    print("EDIT_RUN_FINISHED", flush=True)


if __name__ == "__main__":
    main()
