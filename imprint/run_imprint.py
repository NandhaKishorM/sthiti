"""Arm I: Imprint. The facts are read once (three forward passes each); a recall module is chosen by
the check and scored on the held-out wording and real facts.

    KEDIT_SET=facts python run_imprint.py --out results/imprint

Steps, each timed:
  0. the original model answers the check and test sets (cycle 0, scored inside this run)
  1. learn: three forward passes per fact (subject key, reading of the fact, reading of a non-answer)
  2. candidates (which layer carries the value, how sure the subject match must be): each is checked on
     the check wording and on real-fact check questions, and kept only if it fixes clearly more than it
     breaks and does not clearly hurt the real facts
  3. the best kept candidate is scored on the test wording and test real facts, which nothing above saw
"""

from __future__ import annotations

import argparse
import json
import os

import common as C

from imprint import Imprint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.WORK, "results", "imprint"))
    ap.add_argument("--layers", default="24,28", help="layers whose values are stored")
    ap.add_argument("--choices", default="24;28;24,28", help="layer sets the check chooses from")
    ap.add_argument("--taus", default="0.8,0.85")
    ap.add_argument(
        "--ls", default="auto", help="layer that recognises names; 'auto' = scan on taught vs check wording"
    )
    ap.add_argument("--maxa", type=int, default=0, help="answer tokens to store (0 = 8 for facts, 64 otherwise)")
    ap.add_argument("--a0", type=float, default=2.0)
    ap.add_argument("--a1", type=float, default=1.0)
    ap.add_argument("--replay", type=float, default=1.0, help="after the first token: move toward the reading state")
    ap.add_argument("--no_playback", action="store_true", help="ablation: first token only (no playback, no replay)")
    ap.add_argument("--no_replay", action="store_true", help="ablation: playback adds differences, no replay")
    ap.add_argument("--no_control", action="store_true", help="ablation: value = reading of the fact alone")
    ap.add_argument("--always_fire", action="store_true", help="ablation: no subject trigger (tau_s = -1)")
    ap.add_argument("--skip_base_general", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    maxa = args.maxa or (8 if C.SET == "facts" else 64)
    rec = {"arm": "imprint", "set": C.SET, "args": vars(args), "env": C.env_info(), "phases": {}, "candidates": []}

    with C.Phase("load", rec["phases"]):
        model, tok = C.load_model()
    fs = C.facts()
    pl = C.pools()
    ev = fs[: int(os.environ.get("KEDIT_EVAL_N", "0")) or len(fs)]  # scaling runs score a fixed sample
    check_sets, test_sets = C.item_sets(ev, pl, "check"), C.item_sets(ev, pl, "test")

    with C.Phase("base_eval", rec["phases"]):
        base_check = C.answer_sets(model, tok, check_sets)
        base_test = C.answer_sets(model, tok, test_sets)
        base_general = None if args.skip_base_general else C.general(model, tok)
    rec["base"] = {"check": C.summarize(base_check), "test": C.summarize(base_test), "general": base_general}
    C.log("base", json.dumps(rec["base"]))

    ls = 8 if args.ls == "auto" else int(args.ls)
    imp = Imprint(
        model,
        tok,
        ls=ls,
        layers=[int(x) for x in args.layers.split(",")],
        maxa=maxa,
        a0=args.a0,
        a1=0.0 if args.no_playback else args.a1,
        replay=0.0 if (args.no_playback or args.no_replay) else args.replay,
    )
    if args.ls == "auto":  # once per model: which layer recognises names best
        with C.Phase("calibrate_key_layer", rec["phases"]):
            rec["key_layer_scan"] = imp.scan_key_layer(fs[:1000])
        imp.ls = rec["key_layer_scan"]["chosen"]
        C.log("key layer scan", json.dumps(rec["key_layer_scan"]))
    with C.Phase("learn", rec["phases"]):
        rec["learn"] = imp.learn(fs)
    if args.no_control:  # ablation: value = state after reading the fact, minus nothing
        ctrl = imp._answer_track(fs, "I don't know.", 64)
        for L in imp.V:
            imp.V[L] = imp.V[L] + ctrl[L]  # undo the control subtraction
    C.log("learn", rec["learn"])
    stored_layers = list(imp.layers)

    cands = []
    for ch in args.choices.split(";"):
        for tau in args.taus.split(","):
            cands.append({"layers": [int(x) for x in ch.split(",")], "tau_s": -1.0 if args.always_fire else float(tau)})
    best = None
    for c in cands:
        imp.layers, imp.tau_s = tuple(c["layers"]), c["tau_s"]
        name = "L%s_tau%g" % ("+".join(map(str, c["layers"])), c["tau_s"])
        imp.attach()
        imp.fired = 0
        ph = {}
        try:
            with C.Phase("check", ph):
                after = C.answer_sets(model, tok, check_sets, on_batch=imp.set_mask)
        finally:
            imp.detach()
        verdict = C.check_verdict(base_check, after)
        cand = {
            "name": name,
            **c,
            "phases": ph,
            "check": C.summarize(after, base_check),
            "verdict": verdict,
            "fired_on_check": imp.fired,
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
            best = (score, c, name)
        C.save_json(rec, os.path.join(args.out, "results.json"))
    imp.layers = tuple(stored_layers)

    if best is None:
        rec["chosen"] = None
        C.log("no candidate passed the check; nothing is kept")
        C.save_json(rec, os.path.join(args.out, "results.json"))
        print("IMPRINT_RUN_FINISHED", flush=True)
        return
    rec["chosen"] = best[2]
    imp.layers, imp.tau_s = tuple(best[1]["layers"]), best[1]["tau_s"]
    imp.attach()
    imp.fired = 0
    try:
        with C.Phase("test_eval", rec["phases"]):
            after_test = C.answer_sets(model, tok, test_sets, on_batch=imp.set_mask)
            fired_test = imp.fired
            imp._mask = None  # general text: no padding mask from generate()
            gen = C.general(model, tok)
    finally:
        imp.detach()
    rec["final"] = {"test": C.summarize(after_test, base_test), "general": gen, "fired_on_test_prompts": fired_test}
    keep = {L: imp.V[L] for L in imp.layers}
    imp.V = keep
    rec["size"] = {
        "bytes": imp.size_bytes(),
        "mb": round(imp.size_bytes() / 1e6, 1),
        "facts": len(fs),
        "base_weights_changed": 0,
    }
    imp.save(os.path.join(args.out, "artifact"))
    with open(os.path.join(args.out, "answers.json"), "w") as f:
        json.dump({"base_test": base_test, "imprint_test": after_test}, f)
    C.log("final", json.dumps(rec["final"]))
    C.save_json(rec, os.path.join(args.out, "results.json"))
    print("IMPRINT_RUN_FINISHED", flush=True)


if __name__ == "__main__":
    main()
