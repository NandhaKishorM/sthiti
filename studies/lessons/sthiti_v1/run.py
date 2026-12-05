"""Sthiti's learning loop: a frozen model keeps learning from checked results, one lesson per round.

    python -m sthiti_v1.run                      # the run behind the README's table (one B200, about 45 minutes)

Each round:
  1. New questions arrive (the world doubles: 384, 768, ... 12,288). Before anything is learned from them they are
     answered by the original model, by the model with its lessons, and by the model with its learner beside it.
  2. Every question so far is read again through the model as it now stands, lessons included (closed loop).
  3. Three probes are fitted on the states at the lesson layer: "is this option right" (an `OptionJudge`, which also
     measures how much the learner knows beyond the model), "will the model pick this option", and "does this
     option belong to the subject" (the world's options against out-of-subject practice questions).
  4. The lever is measured through the current model.
  5. The check: the candidate lesson is tried at a few strengths on a fixed set of questions never learned from. A
     strength qualifies if it fixes clearly more answers than it breaks (a sign test at two standard errors) and
     does not clearly hurt the out-of-subject check questions. The best qualifying strength is kept; if none
     qualifies the round adds nothing.
  6. GPQA Diamond, MMLU-Pro and HLE are scored through the model as it now stands.
There is no gradient descent anywhere: the probes are closed form and the one gradient per round only measures the
lever.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .judge import OptionJudge, sign_test
from .lessons import Capture, Lessons, lever
from .model import L, Model, accuracy
from .probe import Probe
from .worlds import benchmark_rows, mmlupro_practice, procedural_rows

BENCHMARKS = ("gpqa_diamond", "mmlupro", "hle_mc")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cosine(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--out", default="results/sthiti")
    ap.add_argument("--layer", type=int, default=46)
    ap.add_argument("--dir", default="grad", choices=("grad", "sep", "probe", "choice"),
                    help="the lever: the answer's gradient (default), or for ablations the mean right minus mean "
                         "wrong state, the probe's own w, or the picked minus the unpicked state")
    ap.add_argument("--where", default="opt", choices=("opt", "all"), help="option states only, or every token")
    ap.add_argument("--signal", default="residual", choices=("residual", "full"),
                    help="residual: push only where 'right' and 'the model will pick' disagree")
    ap.add_argument("--gate", default="field", choices=("field", "none"),
                    help="field: a lesson fades out on questions from other subjects")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--n0", type=int, default=384, help="new questions in the first round; doubles every round")
    ap.add_argument("--n_probe", type=int, default=2400, help="the fixed check set, never learned from")
    ap.add_argument("--n_grad", type=int, default=384, help="questions the lever is measured on")
    ap.add_argument("--n_other", type=int, default=2000, help="out-of-subject questions the subject probe learns from")
    ap.add_argument("--n_other_check", type=int, default=300, help="out-of-subject questions a lesson must not hurt")
    ap.add_argument("--gammas", default="0.5,1,2,4", help="lesson strengths tried at the check")
    ap.add_argument("--grad_bs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--kl_cap", type=float, default=0.03, help="with --where all: drift allowed on ordinary text")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)

    M = Model(a.model)
    lessons = Lessons(M, a.layer, a.where)
    capture = Capture(M, a.layer)
    meta = M.positions

    def read(rows, metas, **kw):
        return M.read(rows, metas, lessons, capture, bs=a.bs, **kw)

    probe = procedural_rows(a.n_probe, seed=41_003)
    mp = [meta(r) for r in probe]
    yp = np.array([r["labels"].index(r["gold"]) for r in probe])
    bench = benchmark_rows(log)
    mb = [meta(r) for r in bench]
    gb = np.array([r["labels"].index(r["gold"]) for r in bench])
    tb = np.array([r["task"] for r in bench])

    def bench_scores(PE):
        return {t: accuracy(PE[tb == t], gb[tb == t]) for t in BENCHMARKS}

    other, oc = [], []
    if a.gate == "field":
        other = mmlupro_practice(a.n_other + a.n_other_check)
        oc, other = other[a.n_other:], other[:a.n_other]
        mo, moc = [meta(r) for r in other], [meta(r) for r in oc]
        yoc = np.array([r["labels"].index(r["gold"]) for r in oc])

    drift = None
    if a.where == "all":  # ordinary prose, to keep an every-token lesson from changing what the model writes
        from datasets import load_dataset
        wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:20000]")
        paras = [t.strip() for t in wt["text"] if len(t.strip()) > 400 and not t.strip().startswith("=")][:32]
        check_text = [M.tok(t, add_special_tokens=False).input_ids[:256] for t in paras]

        @torch.no_grad()
        def seq_lp(s):
            return F.log_softmax(M.model(input_ids=torch.tensor([s], device=M.device)).logits.float()[0], -1)

        lessons.on = False
        ref = [seq_lp(s).topk(64, -1) for s in check_text]
        ref = [(t.indices, t.values) for t in ref]
        lessons.on = True

        def drift():
            tot, n = 0.0, 0
            for s, (ti, tv) in zip(check_text, ref):
                tot += float((tv.exp() * (tv - seq_lp(s).gather(1, ti))).sum())
                n += len(s)
            return tot / max(n, 1)

    PEb0 = read(bench, mb, pushed=False, feats=False)[3]
    results = {"args": vars(a), "bench_original": bench_scores(PEb0), "rounds": []}
    log("model loaded; lessons at layer %d; check set %d; benchmarks as released %s"
        % (a.layer, len(probe), results["bench_original"]))
    tens = lambda v: torch.tensor(v, dtype=torch.float32, device=M.device)  # noqa: E731

    world, mw = [], []
    judge, judge_upto = None, 0
    for r_i in range(1, a.rounds + 1):
        tc = time.time()
        new = procedural_rows(a.n0 * 2 ** (r_i - 1), seed=50_000 + r_i)
        mn = [meta(r) for r in new]
        yn = np.array([r["labels"].index(r["gold"]) for r in new])
        task = np.array([r["task"] for r in new])

        # 1. new questions, before learning them
        PE0 = read(new, mn, pushed=False, feats=False)[3]
        PEp = read(new, mn, feats=False)[3]
        if judge is not None and judge.usable:
            Xn, qn, jn, PEl, OFFn = read(new, mn, upto=judge_upto)  # the model the judge was fitted on
            QF = judge.apply(Xn, qn, jn, PEl, OFFn)
        else:
            QF = PEp
        fresh = {}
        for t in ["all"] + sorted(set(task.tolist())):
            m = np.ones(len(task), bool) if t == "all" else task == t
            fresh[t] = {"original": accuracy(PE0[m], yn[m]), "pushed": accuracy(PEp[m], yn[m]),
                        "with_learner": accuracy(QF[m], yn[m])}

        # 2-3. every question so far, read through the model as it now stands; the three probes
        world += new
        mw += mn
        Wy = np.array([r["labels"].index(r["gold"]) for r in world])
        tr = time.time()
        WX, Wq, Wj, WPE, WOFF = read(world, mw)
        read_sec = time.time() - tr
        tl = time.time()
        judge = OptionJudge(L).fit(WX, Wq, Wj, Wy, WPE, WOFF)
        judge_upto = len(lessons.items)
        w, c = judge.probe.linear()
        learn_sec = time.time() - tl

        # 4. the lever
        Xf = WX.astype(np.float32)
        right = Wj == Wy[Wq]
        sep = Xf[right].mean(0) - Xf[~right].mean(0)
        if a.dir == "sep":
            d = sep
        elif a.dir == "probe":
            d = w
        elif a.dir == "choice":
            pick = Wj == WPE.argmax(1)[Wq]
            d = Xf[pick].mean(0) - Xf[~pick].mean(0)
        else:
            sub = rng.choice(len(world), size=min(a.n_grad, len(world)), replace=False)
            d = lever(M, [world[i] for i in sub], [mw[i] for i in sub], Wy[sub], lessons, a.layer, a.grad_bs)
        d = d / np.linalg.norm(d) * (float(np.linalg.norm(sep)) / 2)
        cand = {"d": tens(d), "w": tens(w), "c": float(c), "d_np": d}
        if a.signal == "residual":
            pick = (Wj == WPE.argmax(1)[Wq]).astype(int)
            wp, cp = Probe().fit(WX, pick).linear()
            cand.update(wp=tens(wp), cp=float(cp))
        if a.gate == "field":
            XO = read(other, mo)[0]
            n_f = min(len(WX), len(XO))  # as many in-subject as out-of-subject option states
            ki = rng.choice(len(WX), size=n_f, replace=False)
            ko = rng.choice(len(XO), size=n_f, replace=False)
            wf, cf = Probe().fit(np.concatenate([WX[ki], XO[ko]]), [1] * n_f + [0] * n_f).linear()
            cand.update(wf=tens(wf), cf=float(cf))
            ocur = read(oc, moc, feats=False)[3].argmax(1) == yoc

        # 5. the check
        cur = read(probe, mp, feats=False)[3].argmax(1) == yp
        trials, best = [], None
        for g in [float(x) for x in a.gammas.split(",")]:
            lessons.items.append(dict(cand, g=g))
            now = read(probe, mp, feats=False)[3].argmax(1) == yp
            kl = drift() if drift else 0.0
            ow = ol = 0
            if a.gate == "field":
                onow = read(oc, moc, feats=False)[3].argmax(1) == yoc
                ow, ol = int((onow & ~ocur).sum()), int((ocur & ~onow).sum())
            lessons.items.pop()
            fixed, broken = int((now & ~cur).sum()), int((cur & ~now).sum())
            ok = kl <= a.kl_cap and sign_test(fixed, broken) and (ol - ow) < max(2 * math.sqrt(ow + ol), 1)
            trials.append({"gamma": g, "probe": float(now.mean()), "wins": fixed, "losses": broken, "kl": kl,
                           "other_wins": ow, "other_losses": ol, "ok": ok})
            if ok and (best is None or now.mean() > best[1]):
                best = (g, float(now.mean()))
        earlier = [it["d_np"] for it in lessons.items]
        if best is not None:
            lessons.items.append(dict(cand, g=best[0]))

        # 6. benchmarks through the model as it now stands
        PEb = read(bench, mb, feats=False)[3]
        rep = judge.report or {}
        rec = {"round": r_i, "new": len(new), "world": len(world), "fresh": fresh,
               "learner": {k: rep.get(k) for k in ("model", "accuracy", "wins", "losses", "usable")},
               "probe_before": float(cur.mean()), "trials": trials, "kept_gamma": best[0] if best else None,
               "pushes": len(lessons.items), "cos_with_earlier": [cosine(d, e) for e in earlier],
               "bench_pushed": bench_scores(PEb),
               "sec": {"read": round(read_sec), "learn": round(learn_sec), "round": round(time.time() - tc)}}
        results["rounds"].append(rec)
        json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
        torch.save({"layer": a.layer, "where": a.where, "dir": a.dir, "items": lessons.state()},
                   os.path.join(a.out, "lessons.pt"))
        log("round %d: world %d | new questions: original %.3f, with lessons %.3f, with learner %.3f | learner "
            "held-out %.3f -> %.3f (%s/%s, trusted %s) | check %.3f; trials %s; kept %s; lessons %d | benchmarks %s"
            % (r_i, len(world), fresh["all"]["original"], fresh["all"]["pushed"], fresh["all"]["with_learner"],
               rep.get("model") or 0, rep.get("accuracy") or 0, rep.get("wins"), rep.get("losses"), rep.get("usable"),
               float(cur.mean()), [(t["gamma"], round(t["probe"], 3), t["wins"], t["losses"], t["other_wins"],
                                    t["other_losses"]) for t in trials], best, len(lessons.items),
               rec["bench_pushed"]))
    log("done in %.0f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
