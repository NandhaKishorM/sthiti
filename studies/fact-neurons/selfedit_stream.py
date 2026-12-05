"""Continuous learning: facts arrive in batches and are written one batch at a time into the edited model.

    KEDIT_SET=facts KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json \\
        python selfedit_stream.py --batches 20 --per 50 --out runs/stream

The knowledge self-edit (selfedit_facts.py) as a stream. What is computed once: the statistics of tokens the
neurons must stay off for (ordinary text, questions about facts the model knows): their covariance, mean and the
near-constant direction. Edits at layer L never change what layer L reads, so these never go stale. Per batch:
  keys    two forward passes per fact (taught and check wording) and a solve with the cached covariance
  guard   every earlier fact's threshold is re-checked against the new names, and raised where a new name would
          trip it (a few multiplications), so older facts never fire on newer ones
  values  fitted in the model as it now is (all earlier facts written)
After each batch: the new facts, every earlier fact, the known facts, and every few batches WikiText; seconds
per fact for keys and for values.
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

D = 6.0


def grow_all(model, K):
    """K zero slots in every layer's feed-forward (one width throughout); returns the first new index."""
    start = None
    for blk in C.decoder_layers(model):
        idx = DenseBank(find_ffn(blk)).grow(K)
        start = int(idx[0]) if start is None else start
    tc = model.config.get_text_config()
    tc.intermediate_size = tc.intermediate_size + K
    return start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--per", type=int, default=50)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr_rel", type=float, default=0.05)
    ap.add_argument("--cap_rel", type=float, default=2.5)
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--wiki_every", type=int, default=5)
    ap.add_argument("--value_batch", type=int, default=16, help="facts per value-fit pass (memory)")
    ap.add_argument("--eval_every", type=int, default=1, help="score every N batches (window = the last N batches)")
    ap.add_argument("--no_check", action="store_true",
                    help="threshold from the taught question alone (no check wording)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"args": vars(args), "batches": []}
    model, tok = C.load_model()
    L = args.layer
    N = args.batches * args.per
    fs = C.facts()[:N]
    pl = C.pools()
    known_sets = {"same_rel_test": pl["same_rel_test"], "other_rel_test": pl["other_rel_test"]}
    base_known = C.answer_sets(model, tok, known_sets)
    base_gen = C.general(model, tok)
    rec["base_general"] = base_gen

    # once: what the neurons must stay off for
    t0 = time.perf_counter()
    from datasets import load_dataset
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
            if len(t.split()) > 40][:200]
    known_q = [C.chat(tok, it["question"]) for k in ("same_rel_check", "other_rel_check") for it in pl[k]]
    neg = torch.cat([all_positions(model, tok, wiki, L), all_positions(model, tok, known_q, L)])
    c, m_c, snr = constant_direction(neg)
    mu = neg.mean(0)
    S = torch.cov((neg - mu).T)
    S = S + 1e-2 * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0], device=S.device)
    S_chol = torch.linalg.cholesky(S)
    rec["once_seconds"] = round(time.perf_counter() - t0, 1)
    bank = DenseBank(find_ffn(C.decoder_layers(model)[L]))
    f0 = grow_all(model, 2 * N)
    cdir = c / m_c
    W_all = torch.zeros(N, S.shape[0], device=model.device)       # discriminant keys of every stored fact
    lo_all = torch.zeros(N, device=model.device)                   # lowest own score (taught or check)
    hi_all = torch.full((N,), -1e9, device=model.device)            # highest score of anything else
    K_all = torch.zeros(0, S.shape[0], device=model.device)         # stored names (taught and check states)
    owner_all = torch.zeros(0, dtype=torch.long, device=model.device)

    def write_gates(js):
        tau = (lo_all[js] + hi_all[js]) / 2
        margin = lo_all[js] - hi_all[js]
        beta = torch.where(margin > 0, 24.0 / margin.clamp(min=1e-6), torch.zeros_like(margin))
        gate = beta[:, None] * (W_all[js] - (tau + W_all[js] @ mu)[:, None] * cdir[None, :])
        idx1 = torch.tensor([f0 + j for j in js.tolist()], device=model.device)
        idx2 = idx1 + N
        with torch.no_grad():
            bank.gate.weight[idx1] = gate.to(bank.gate.weight.dtype)
            bank.gate.weight[idx2] = (gate - D * cdir[None, :]).to(bank.gate.weight.dtype)
            bank.up.weight[idx1] = cdir.to(bank.up.weight.dtype).expand(len(js), -1)
            bank.up.weight[idx2] = cdir.to(bank.up.weight.dtype).expand(len(js), -1)
        return margin

    times = []
    for b in range(args.batches):
        js = torch.arange(b * args.per, (b + 1) * args.per, device=model.device)
        fb = fs[b * args.per:(b + 1) * args.per]
        t_k = time.perf_counter()
        tp = [C.chat(tok, f["question"]) for f in fb]
        cw = "question" if args.no_check else "check_question"
        cp = [C.chat(tok, f[cw]) for f in fb]
        kt = states_at(model, tok, tp, [subject_last_token(tok, p, f["subject"], f["question"])
                                        for p, f in zip(tp, fb)], L)
        kc = states_at(model, tok, cp, [subject_last_token(tok, p, f["subject"], f[cw]) for p, f in zip(cp, fb)], L)
        Wb = torch.cholesky_solve((kt - mu).T, S_chol).T
        W_all[js] = Wb
        lo_all[js] = torch.minimum(((kt - mu) * Wb).sum(-1), ((kc - mu) * Wb).sum(-1))
        neg_s = torch.cat([((neg[i:i + 4096] - mu) @ Wb.T) for i in range(0, neg.shape[0], 4096)])
        hi_all[js] = torch.quantile(neg_s, 0.9999, dim=0)
        newK = torch.cat([kt, kc])
        new_owner = torch.cat([js, js])
        # the new names against every stored fact (old and new), and the stored names against the new facts
        stored = torch.arange(0, (b + 1) * args.per, device=model.device)
        sc = (newK - mu) @ W_all[stored].T                         # (2 per) x stored
        sc[new_owner[:, None] == stored[None, :]] = -1e9
        raise_old = sc.max(0).values
        bumped = int((raise_old > hi_all[stored]).sum())
        hi_all[stored] = torch.maximum(hi_all[stored], raise_old)
        if K_all.shape[0]:
            sc2 = (K_all - mu) @ Wb.T                              # old names against the new facts
            hi_all[js] = torch.maximum(hi_all[js], sc2.max(0).values)
        K_all = torch.cat([K_all, newK])
        owner_all = torch.cat([owner_all, new_owner])
        margin = write_gates(stored)
        ok_new = (margin[js] > 0).float()
        t_keys = time.perf_counter() - t_k
        t_v = time.perf_counter()
        V, _ = find_values(model, tok, fb, L, args.steps, args.lr_rel, args.cap_rel, batch=args.value_batch,
                           extra=args.extra)
        t_vals = time.perf_counter() - t_v
        V = V * ok_new[:, None]
        with torch.no_grad():
            idx1 = torch.tensor([f0 + j for j in js.tolist()], device=model.device)
            bank.down.weight[:, idx1] = (V.T / D).to(bank.down.weight.dtype)
            bank.down.weight[:, idx1 + N] = (-V.T / D).to(bank.down.weight.dtype)
            # a disabled fact's second neuron still sits at silu(-D) on every token
            dead = (margin <= 0).nonzero()[:, 0]
            bank.down.weight[:, f0 + dead] = 0
            bank.down.weight[:, f0 + dead + N] = 0

        def acc(rows, word):
            items = [{"id": f["id"], "question": f[word],
                      "refs": json.loads(f["refs"]) if f.get("refs") else [f["answer"]]}
                     for f in rows]
            ans = C.generate(model, tok, [it["question"] for it in items])
            return round(sum(C.matches(a, it["refs"]) for a, it in zip(ans, items)) / len(items), 4)
        times.append((t_keys, t_vals))
        if (b + 1) % args.eval_every and b + 1 != args.batches:
            continue
        w0 = max(0, (b + 1 - args.eval_every) * args.per)
        window = fs[w0:(b + 1) * args.per]
        known = C.answer_sets(model, tok, known_sets)
        sm = C.summarize(known, base_known)
        tk = sum(t[0] for t in times[-args.eval_every:]) / (args.eval_every * args.per)
        tv = sum(t[1] for t in times[-args.eval_every:]) / (args.eval_every * args.per)
        row = {"batch": b + 1, "facts_stored": int((b + 1) * args.per),
               "new_test": acc(window, "test_question"), "new_taught": acc(window, "question"),
               "all_earlier_test": acc(fs[:w0], "test_question") if w0 else None,
               "known_kept": [sm["same_rel_test"].get("kept_match"), sm["other_rel_test"].get("kept_match")],
               "separable": round(float(ok_new.mean()), 3), "older_thresholds_raised": bumped,
               "older_disabled": int((margin[:b * args.per] <= 0).sum()) if b else 0,
               "keys_s_per_fact": round(tk, 3), "values_s_per_fact": round(tv, 3)}
        if (b + 1) % args.wiki_every == 0 or b + 1 == args.batches:
            row["general"] = C.general(model, tok)
        rec["batches"].append(row)
        log("batch", json.dumps(row))
        save(rec, os.path.join(args.out, "results.json"))
    print("STREAM_DONE", flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
