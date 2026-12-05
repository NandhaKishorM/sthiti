"""Continuous learning on a laptop CPU: facts arrive one at a time and are written into the model's weights.

    KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_SET=facts KEDIT_FACTS=facts_popqa_q08.csv \\
        KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json \\
        python cpu_continual.py --layer 5 --facts 20 --out runs/cpu_continual_q08

No GPU. Once, at start: the statistics of what the neurons must stay off for (ordinary text, questions about facts
the model knows). Then for every arriving fact, timed separately:
  keys    2 forward passes (taught and check wording) and a solve with the cached covariance; older facts'
          thresholds re-checked against the new name
  values  the value fit (steps x phrasings forward-and-backward passes of one short prompt; weights never trained)
  write   the neuron pair's rows and columns
and the fact is asked right away in its taught and its new wording. At the end: every fact learned so far, and a
sample of questions about facts the model already knew, against the model before any edit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selfedit import constant_direction, log, save  # noqa: E402  (first: puts KEDIT_CODE on the path)

# isort: split
import common as C  # noqa: E402
from ffn_adapter import DenseBank, find_ffn  # noqa: E402
from memit import subject_last_token  # noqa: E402
from selfedit_facts import all_positions, find_values, states_at  # noqa: E402
from selfedit_stream import D, grow_all  # noqa: E402


def refs(f):
    return json.loads(f["refs"]) if f.get("refs") else [f["answer"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--facts", type=int, default=20)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr_rel", type=float, default=0.1)
    ap.add_argument("--cap_rel", type=float, default=2.5)
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n_known", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    rec = {"args": vars(args), "machine": os.environ.get("MACHINE", "cpu"), "facts": []}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(C.MODEL)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL, dtype=torch.float32)
    model.eval()
    model.requires_grad_(False)
    rec["load_seconds"] = round(time.perf_counter() - t0, 1)
    L = args.layer
    fs = C.facts()[:args.facts]
    N = len(fs)
    pl = C.pools()
    known = (pl["same_rel_test"] + pl["other_rel_test"])[:args.n_known]
    base_known = C.generate(model, tok, [it["question"] for it in known], batch=16)

    t0 = time.perf_counter()                             # once: what the neurons must stay off for
    from datasets import load_dataset
    wiki = [t for t in load_dataset("Salesforce/wikitext", os.environ.get("WIKI_CONFIG", "wikitext-2-raw-v1"),
                                    split="train")["text"]
            if len(t.split()) > 40][:60]
    known_q = [C.chat(tok, it["question"]) for k in ("same_rel_check", "other_rel_check") for it in pl[k]][:200]
    neg = torch.cat([all_positions(model, tok, wiki, L, batch=8), all_positions(model, tok, known_q, L, batch=16)])
    c, m_c, snr = constant_direction(neg)
    mu = neg.mean(0)
    S = torch.cov((neg - mu).T)
    S = S + 1e-2 * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0])
    S_chol = torch.linalg.cholesky(S)
    rec["once_seconds"] = round(time.perf_counter() - t0, 1)
    log("once", rec["once_seconds"], "s; negatives", neg.shape[0])
    bank = DenseBank(find_ffn(C.decoder_layers(model)[L]))
    f0 = grow_all(model, 2 * N)
    cdir = c / m_c
    W = torch.zeros(N, S.shape[0])
    lo = torch.zeros(N)
    hi = torch.full((N,), -1e9)
    names = torch.zeros(0, S.shape[0])

    for j, f in enumerate(fs):
        t_k = time.perf_counter()
        tp, cp = C.chat(tok, f["question"]), C.chat(tok, f["check_question"])
        kt = states_at(model, tok, [tp], [subject_last_token(tok, tp, f["subject"], f["question"])], L, batch=1)
        kc = states_at(model, tok, [cp], [subject_last_token(tok, cp, f["subject"], f["check_question"])], L, batch=1)
        w = torch.cholesky_solve((kt - mu).T, S_chol).T[0]
        W[j] = w
        lo[j] = min(float((kt[0] - mu) @ w), float((kc[0] - mu) @ w))
        hi[j] = float(torch.quantile((neg - mu) @ w, 0.9999))
        if names.shape[0]:
            hi[j] = max(float(hi[j]), float(((names - mu) @ w).max()))
            new_sc = (torch.cat([kt, kc]) - mu) @ W[:j].T                 # the new name against older facts
            hi[:j] = torch.maximum(hi[:j], new_sc.max(0).values)
        names = torch.cat([names, kt, kc])
        js = torch.arange(0, j + 1)
        tau, margin = (lo[js] + hi[js]) / 2, lo[js] - hi[js]
        beta = torch.where(margin > 0, 24.0 / margin.clamp(min=1e-6), torch.zeros_like(margin))
        gate = beta[:, None] * (W[js] - (tau + W[js] @ mu)[:, None] * cdir[None, :])
        with torch.no_grad():
            bank.gate.weight[f0 + js] = gate
            bank.gate.weight[f0 + N + js] = gate - D * cdir[None, :]
            bank.up.weight[f0 + js] = cdir.expand(len(js), -1)
            bank.up.weight[f0 + N + js] = cdir.expand(len(js), -1)
        t_keys = time.perf_counter() - t_k
        t_v = time.perf_counter()
        V, _ = find_values(model, tok, [f], L, args.steps, args.lr_rel, args.cap_rel, batch=1, extra=args.extra)
        t_vals = time.perf_counter() - t_v
        ok = float(margin[-1] > 0)
        with torch.no_grad():
            bank.down.weight[:, f0 + j] = V[0] * ok / D
            bank.down.weight[:, f0 + N + j] = -V[0] * ok / D
            # a disabled fact's second neuron still sits at silu(-D) on every token
            dead = js[margin <= 0]
            bank.down.weight[:, f0 + dead] = 0
            bank.down.weight[:, f0 + N + dead] = 0
        a_taught, a_test = C.generate(model, tok, [f["question"], f["test_question"]], batch=2)
        row = {"fact": j + 1, "subject": f["subject"], "answer": f["answer"],
               "taught_right": C.matches(a_taught, refs(f)), "test_right": C.matches(a_test, refs(f)),
               "test_answer": a_test, "keys_seconds": round(t_keys, 2), "values_seconds": round(t_vals, 2),
               "separable": bool(ok)}
        rec["facts"].append(row)
        log("fact", json.dumps(row))
        save(rec, os.path.join(args.out, "results.json"))

    t0 = time.perf_counter()                             # every fact learned so far, and the known facts
    ans = C.generate(model, tok, [f["test_question"] for f in fs], batch=16)
    rec["all_learned_test"] = round(sum(C.matches(a, refs(f)) for a, f in zip(ans, fs)) / N, 4)
    ans = C.generate(model, tok, [f["question"] for f in fs], batch=16)
    rec["all_learned_taught"] = round(sum(C.matches(a, refs(f)) for a, f in zip(ans, fs)) / N, 4)
    now_known = C.generate(model, tok, [it["question"] for it in known], batch=16)
    was = [i for i, (a, it) in enumerate(zip(base_known, known)) if C.matches(a, it["refs"])]
    rec["known_kept"] = round(sum(C.matches(now_known[i], known[i]["refs"]) for i in was) / max(1, len(was)), 4)
    rec["known_answers_changed"] = sum(a != b for a, b in zip(base_known, now_known))
    ks = [r["keys_seconds"] for r in rec["facts"]]
    vs = [r["values_seconds"] for r in rec["facts"]]
    rec["per_fact_seconds"] = {"keys_median": sorted(ks)[len(ks) // 2], "values_median": sorted(vs)[len(vs) // 2],
                               "total_median": sorted(k + v for k, v in zip(ks, vs))[len(ks) // 2]}
    rec["final_check_seconds"] = round(time.perf_counter() - t0, 1)
    log("done", json.dumps({k: rec[k] for k in ("all_learned_test", "all_learned_taught", "known_kept",
                                                 "known_answers_changed", "per_fact_seconds")}))
    save(rec, os.path.join(args.out, "results.json"))
    print("CPU_CONTINUAL_DONE", flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
