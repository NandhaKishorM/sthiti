"""The lever test: is there a direction inside the model that carries the learner's judgement into its own answer?

    python -m sthiti_v1.lever_test             # results/growlever: one B200, about 15 minutes

On 3,000 training and 600 unseen physics and biology questions, a learner (`OptionJudge`) is fitted on the model's
state after each option at layers 31 and 46. Then, at one layer, the state after each option is pushed,

    h <- h + gamma * signal * d,

and the model's own answer is scored on the unseen questions:

  d        sep     mean state of right options - mean state of wrong ones
           probe   the probe's own direction w (log-odds = w . h + c)
           choice  mean state of the option the model picks - mean of the others
           grad    the lever: the gradient of the model's answer with respect to the option state, averaged
  signal   learner the probe's judgement, tanh(log-odds / 2)
           oracle  the truth, +1 for the right option and -1 for wrong ones: can this direction move the answer at all?
  where    opt     only the state after each option;   all  every token (learner signal only)

All directions get the same length (half the distance between the right and wrong means), so gamma is comparable.
If a direction with the learner's signal brings the pushed model close to "the learner beside it", the learning can
be moved into the model; if even the oracle cannot move the answer, no lesson along it can.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .judge import OptionJudge
from .model import L, Model, accuracy
from .worlds import procedural_rows

GAMMAS = {"learner": (0.5, 1.0, 2.0, 4.0, 8.0), "oracle": (1.0, 4.0, 16.0), "all": (0.5, 1.0, 2.0, 4.0)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Push:
    """h <- h + g * signal * d inside one layer: at the given (row, position) pairs, or at every token."""

    def __init__(self, model, layer):
        self.cfg = None
        model.layer(layer).register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        c = self.cfg
        if c is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        if c["where"] == "all":
            hf = h.float()
            h2 = (hf + c["g"] * torch.tanh((hf @ c["w"] + c["c"]) / 2)[..., None] * c["d"]).to(h.dtype)
        else:
            bi, pi = c["bi"], c["pi"]
            hs = h[bi, pi].float()
            s = torch.tanh((hs @ c["w"] + c["c"]) / 2) if c["sig"] is None else c["sig"]
            h2 = h.clone()
            h2[bi, pi] = (hs + c["g"] * s[:, None] * c["d"]).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


class Read:
    """Every layer's output at the option states, for several layers at once."""

    def __init__(self, model, layers):
        self.on, self.box = False, {}
        for i in layers:
            model.layer(i).register_forward_hook(self._hook(i))

    def _hook(self, i):
        def h(mod, inp, out):
            if self.on:
                self.box[i] = out[0] if isinstance(out, tuple) else out
        return h


@torch.no_grad()
def read(model, reader, layers, rows, metas, bs):
    nopt = np.array([len(m[1]) for m in metas])
    start = np.concatenate([[0], np.cumsum(nopt)[:-1]]).astype(int)
    q = np.repeat(np.arange(len(rows)), nopt)
    j = np.concatenate([np.arange(k) for k in nopt])
    X, PE, OFF = None, np.zeros((len(rows), L), np.float32), np.zeros((len(rows), L), bool)
    reader.on = True
    try:
        for idx, ids, attn, bi, pi in model.batches(rows, metas, bs):
            logits = model.model(input_ids=ids, attention_mask=attn, logits_to_keep=1).logits.float()[:, -1]
            lp = F.log_softmax(logits, -1)
            f = torch.cat([reader.box[i][bi, pi].float() for i in layers], -1).half().cpu().numpy()
            if X is None:
                X = np.zeros((int(nopt.sum()), f.shape[1]), np.float16)
            c = 0
            for b, i in enumerate(idx):
                k = int(nopt[i])
                X[start[i]:start[i] + k] = f[c:c + k]
                c += k
                codes = model.codes(rows[i])
                pc = lp[b, codes].exp().cpu().numpy().astype(np.float64)
                PE[i, :len(codes)] = pc / max(pc.sum(), 1e-12)
                OFF[i, :len(codes)] = True
            reader.box.clear()
    finally:
        reader.on = False
    return X, q, j, PE, OFF


@torch.no_grad()
def answer_probs(model, rows, metas, push, cfg, bs):
    PE = np.zeros((len(rows), L), np.float32)
    for idx, ids, attn, bi, pi in model.batches(rows, metas, bs):
        pairs = [(i, k) for i in idx for k in range(len(metas[i][1]))]
        push.cfg = cfg(bi, pi, pairs)
        try:
            logits = model.model(input_ids=ids, attention_mask=attn, logits_to_keep=1).logits.float()[:, -1]
            lp = F.log_softmax(logits, -1)
        finally:
            push.cfg = None
        for b, i in enumerate(idx):
            codes = model.codes(rows[i])
            pc = lp[b, codes].exp().cpu().numpy().astype(np.float64)
            PE[i, :len(codes)] = pc / max(pc.sum(), 1e-12)
    return PE


def gradient_directions(model, rows, metas, y, layers, bs):
    """Per layer: the mean over questions of (gradient at the right option - mean gradient at the wrong options) of
    log p(right letter | offered letters); and how consistent the per-question directions are."""
    box, hooks, first = {}, [], min(layers)

    def mk(i):
        def h(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if i == first:
                t = t.detach().requires_grad_(True)
            else:
                t.retain_grad()
            box[i] = t
            return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return h

    for i in layers:
        hooks.append(model.layer(i).register_forward_hook(mk(i)))
    per = {i: [] for i in layers}
    try:
        for idx, ids, attn, bi, pi in model.batches(rows, metas, bs):
            with torch.enable_grad():
                logits = model.model(input_ids=ids, attention_mask=attn, logits_to_keep=1).logits.float()[:, -1]
                loss = 0.0
                for b, i in enumerate(idx):
                    codes = torch.tensor(model.codes(rows[i]), device=model.device)
                    loss = loss + F.log_softmax(logits[b, codes], -1)[int(y[i])]
                loss.backward()
            T = ids.shape[1]
            for layer in layers:
                G = box[layer].grad
                for b, i in enumerate(idx):
                    pad = T - len(metas[i][0])
                    gi = G[b, torch.tensor([p + pad for p in metas[i][1]], device=model.device)].double()
                    k = int(y[i])
                    per[layer].append((gi[k] - torch.cat([gi[:k], gi[k + 1:]]).mean(0)).float().cpu())
            box.clear()
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for layer in layers:
        P = torch.stack(per[layer]).double()
        m = P.mean(0)
        cos = F.cosine_similarity(P, m[None], dim=1)
        out[layer] = {"d": m.numpy(), "mean_cos": float(cos.mean()),
                      "share_positive": float((cos > 0).double().mean())}
    return out


def cosine(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--out", default="results/lever_test")
    ap.add_argument("--layers", default="31,46")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_test", type=int, default=600)
    ap.add_argument("--n_grad", type=int, default=384)
    ap.add_argument("--grad_bs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    layers = [int(x) for x in a.layers.split(",")]

    M = Model(a.model)
    push = {i: Push(M, i) for i in layers}
    reader = Read(M, layers)
    train = procedural_rows(a.n_train, seed=31_001)
    test = procedural_rows(a.n_test, seed=31_002)
    ytr = np.array([r["labels"].index(r["gold"]) for r in train])
    yte = np.array([r["labels"].index(r["gold"]) for r in test])
    task = np.array([r["task"] for r in test])
    mtr, mte = [M.positions(r) for r in train], [M.positions(r) for r in test]
    Xtr, qtr, jtr, PEtr, OFFtr = read(M, reader, layers, train, mtr, a.bs)
    Xte, qte, jte, PEte, OFFte = read(M, reader, layers, test, mte, a.bs)
    H = Xtr.shape[1] // len(layers)
    right0 = PEte.argmax(1) == yte

    def by_task(Q):
        out = {"all": accuracy(Q, yte)}
        for t in sorted(set(task.tolist())):
            out[t] = accuracy(Q[task == t], yte[task == t])
        return out

    res = {"args": vars(a), "n_train": len(train), "n_test": len(test), "original": by_task(PEte), "layers": {}}
    log("model loaded; %d train / %d test questions; the model alone on test %s"
        % (len(train), len(test), res["original"]))
    both = OptionJudge(L).fit(Xtr, qtr, jtr, ytr, PEtr, OFFtr)
    res["learner_both_layers"] = {"test": by_task(both.apply(Xte, qte, jte, PEte, OFFte)),
                                  "report": {k: (both.report or {}).get(k)
                                             for k in ("model", "accuracy", "wins", "losses", "usable")}}
    log("learner over layers %s: test %s" % (layers, res["learner_both_layers"]["test"]))
    G = gradient_directions(M, train[:a.n_grad], mtr[:a.n_grad], ytr[:a.n_grad], layers, a.grad_bs)

    for li, layer in enumerate(layers):
        sl = slice(li * H, (li + 1) * H)
        Xl = np.ascontiguousarray(Xtr[:, sl])
        judge = OptionJudge(L).fit(Xl, qtr, jtr, ytr, PEtr, OFFtr)
        Q = judge.apply(np.ascontiguousarray(Xte[:, sl]), qte, jte, PEte, OFFte)
        w, c = judge.probe.linear()
        Xf = Xl.astype(np.float32)
        right = jtr == ytr[qtr]
        pick = jtr == PEtr.argmax(1)[qtr]
        sep = Xf[right].mean(0) - Xf[~right].mean(0)
        choice = Xf[pick].mean(0) - Xf[~pick].mean(0)
        unit = float(np.linalg.norm(sep)) / 2
        raw = {"sep": sep, "probe": w, "choice": choice, "grad": G[layer]["d"]}
        dirs = {k: v / np.linalg.norm(v) * unit for k, v in raw.items()}
        lres = {"learner": {"test": by_task(Q), "report": {k: (judge.report or {}).get(k) for k in (
                    "model", "accuracy", "wins", "losses", "usable")}},
                "unit": unit, "state_norm": float(np.linalg.norm(Xf, axis=1).mean()),
                "grad_consistency": {k: G[layer][k] for k in ("mean_cos", "share_positive")},
                "cosines": {"%s~%s" % (x, y): cosine(raw[x], raw[y])
                            for i, x in enumerate(raw) for y in list(raw)[i + 1:]},
                "trials": []}
        log("layer %d: learner on test %s | cosines %s" % (layer, lres["learner"]["test"],
                                                          {k: round(v, 3) for k, v in lres["cosines"].items()}))
        wt = torch.tensor(w, dtype=torch.float32, device=M.device)
        for dn, d in dirs.items():
            dt = torch.tensor(d, dtype=torch.float32, device=M.device)
            for where, sig in (("opt", "learner"), ("opt", "oracle"), ("all", "learner")):
                for g in GAMMAS["all" if where == "all" else sig]:
                    def cfg(bi, pi, pairs, g=g, where=where, sig=sig):
                        s = None
                        if sig == "oracle":
                            s = torch.tensor([1.0 if k == yte[i] else -1.0 for i, k in pairs], device=M.device)
                        return {"where": where, "g": g, "d": dt, "w": wt, "c": c, "sig": s, "bi": bi, "pi": pi}
                    P = answer_probs(M, test, mte, push[layer], cfg, a.bs)
                    now = P.argmax(1) == yte
                    t = {"dir": dn, "where": where, "signal": sig, "gamma": g, "test": by_task(P),
                         "wins": int((now & ~right0).sum()), "losses": int((right0 & ~now).sum())}
                    lres["trials"].append(t)
                    log("layer %d %-6s %-3s %-7s gamma %4.1f: pushed %.3f (fixed %d, broken %d)"
                        % (layer, dn, where, sig, g, t["test"]["all"], t["wins"], t["losses"]))
        res["layers"][str(layer)] = lres
        json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    log("done in %.0f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
