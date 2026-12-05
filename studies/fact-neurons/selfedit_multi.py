"""Knowledge self-edit, several layers: each fact gets a neuron pair in every chosen layer, at the subject.

    KEDIT_SET=facts KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json \\
        python selfedit_multi.py --layers 4,6,8 --out runs/popqa_multi

selfedit_facts.py writes one vector per fact at one layer. That is little room for a rare multi-word answer, and
LoRA learned much more. Here the same fact is written at several layers at once (MEMIT spreads its edits the same
way): one discriminant key per layer, and one value per layer, all fitted together, so the layers share the work.
Every layer of the checkpoint already carries the same number of neuron slots (zeros where unused), so writing
into three layers costs no more space than one. The value fit also sees more contexts: four prefixes on the
taught question and two more phrasings per relation (never the check or test wording).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selfedit import Neurons, constant_direction, log, save  # noqa: E402  (first: puts KEDIT_CODE on the path)

# isort: split
import common as C  # noqa: E402
from memit import subject_last_token  # noqa: E402
from selfedit_facts import EXTRA, all_positions, states_at  # noqa: E402

PREFIXES = ["", "Answer briefly. ", "Quick question: ", "I am curious. "]
D = 6.0


def value_questions(f, extra=True):
    qs = [pre + f["question"] for pre in PREFIXES]
    if extra:
        for t in EXTRA.get(f["relation"], []):
            q = t.format(s=f["subject"])
            qs.append(q[0].upper() + q[1:])
    return qs


def layer_gate(model, tok, fs, L, taught_p, check_p, neg_sets):
    """One discriminant key per fact at layer L, its threshold, and the soft-step neuron pair (see selfedit_facts)."""
    kt = states_at(model, tok, taught_p, [subject_last_token(tok, p, f["subject"], f["question"])
                                          for p, f in zip(taught_p, fs)], L)
    kc = states_at(model, tok, check_p, [subject_last_token(tok, p, f["subject"], f["check_question"])
                                         for p, f in zip(check_p, fs)], L)
    neg = torch.cat([all_positions(model, tok, texts, L) for texts in neg_sets])
    allx = torch.cat([kt, neg])
    c, m_c, snr = constant_direction(allx)
    mu = allx.mean(0)
    S = torch.cov((neg - neg.mean(0)).T)
    S = S + 1e-2 * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0], device=S.device)
    Wk = torch.linalg.solve(S, (kt - mu).T).T
    n = len(fs)
    own_t, own_c = ((kt - mu) * Wk).sum(-1), ((kc - mu) * Wk).sum(-1)
    neg_s = torch.cat([((neg[i:i + 4096] - mu) @ Wk.T) for i in range(0, neg.shape[0], 4096)])
    eye = torch.eye(n, dtype=torch.bool, device=kt.device)
    other = torch.maximum(((kt - mu) @ Wk.T).masked_fill(eye, -1e9).max(0).values,
                          ((kc - mu) @ Wk.T).masked_fill(eye, -1e9).max(0).values)
    neg_hi = torch.maximum(torch.quantile(neg_s, 0.9999, dim=0), other)
    lo = torch.minimum(own_t, own_c)
    tau, margin = (lo + neg_hi) / 2, lo - neg_hi
    beta = torch.where(margin > 0, 24.0 / margin.clamp(min=1e-6), torch.zeros_like(margin))
    gate = beta[:, None] * (Wk - (tau + Wk @ mu)[:, None] * (c / m_c)[None, :])
    gate2 = torch.cat([gate, gate - D * (c / m_c)[None, :]])
    up = (c / m_c)[None, :].expand(2 * n, -1)
    ok = (margin > 0).float()
    zc = (kc * gate).sum(-1)
    info = {"layer": L, "constant_direction_snr": round(snr, 1), "separable_facts": round(float(ok.mean()), 4),
            "margin_median_rel": round(float((margin / own_t.abs()).median()), 4),
            "check_key_step_median": round(float(((F.silu(zc) - F.silu(zc - D)) / D).median()), 4)}
    return gate2 * torch.cat([ok, ok])[:, None], up, ok, info


def find_values_multi(model, tok, fs, layers, steps, lr_rel, cap_rel, batch=16):
    """One vector per fact per layer, added at that layer's MLP output at the subject's last token, fitted
    together so the model gives the answer (teacher-forced) in every value context."""
    blocks = {L: C.decoder_layers(model)[L] for L in layers}
    end = tok.convert_tokens_to_ids("<|im_end|>")
    tok.padding_side = "left"
    d = model.config.get_text_config().hidden_size
    V = {L: torch.zeros(len(fs), d, device=model.device) for L in layers}
    losses = []
    for s in range(0, len(fs), batch):
        sub = fs[s:s + batch]
        rows, owner, spos = [], [], []
        for j, f in enumerate(sub):
            for q in value_questions(f):
                p = C.chat(tok, q)
                rows.append((tok(p, add_special_tokens=False)["input_ids"],
                             tok(f["answer"], add_special_tokens=False)["input_ids"] + [end]))
                owner.append(j)
                spos.append(subject_last_token(tok, p, f["subject"], q))
        T = max(len(a) + len(b) for a, b in rows)
        ids = torch.full((len(rows), T), tok.pad_token_id)
        lab = torch.full((len(rows), T), -100)
        mask = torch.zeros((len(rows), T), dtype=torch.long)
        pos = []
        for b, (pi, ai) in enumerate(rows):
            x = pi + ai
            ids[b, T - len(x):] = torch.tensor(x)
            lab[b, T - len(ai):] = torch.tensor(ai)
            mask[b, T - len(x):] = 1
            pos.append(T - len(x) + spos[b])
        ids, lab, mask = ids.to(model.device), lab.to(model.device), mask.to(model.device)
        pos = torch.tensor(pos, device=model.device)
        own = torch.tensor(owner, device=model.device)
        ar = torch.arange(len(rows), device=model.device)
        cnt = torch.bincount(own, minlength=len(sub)).clamp(min=1)
        cap = {}
        hs = [blocks[L].register_forward_hook(lambda m, i, o, L=L: cap.__setitem__(
            L, (o[0] if isinstance(o, tuple) else o)[ar, pos].float().norm(dim=-1))) for L in layers]
        try:
            with torch.no_grad():
                model.model(input_ids=ids, attention_mask=mask)
        finally:
            for h in hs:
                h.remove()
        hn = {L: torch.zeros(len(sub), device=model.device).index_add_(0, own, cap[L]) / cnt for L in layers}
        delta = {L: torch.zeros(len(sub), d, device=model.device, requires_grad=True) for L in layers}
        opt = torch.optim.Adam(list(delta.values()), lr=1.0 / d ** 0.5)
        tgt = lab[:, 1:]
        valid = tgt != -100
        n_row = valid.sum(1).clamp(min=1)
        sel = valid.nonzero()

        def adder(L):
            def add(m, i, o):
                o = o.clone()
                o[ar, pos] = o[ar, pos] + (delta[L][own] * (lr_rel * hn[L][own])[:, None]).to(o.dtype)
                return o
            return add
        hs = [blocks[L].mlp.register_forward_hook(adder(L)) for L in layers]
        try:
            for _ in range(steps):
                with torch.autocast("cuda", dtype=torch.bfloat16):    # the answer positions only
                    hid = model.get_decoder()(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
                    logits = model.get_output_embeddings()(hid[sel[:, 0], sel[:, 1]])
                ce = F.cross_entropy(logits.float(), tgt[sel[:, 0], sel[:, 1]], reduction="none")
                loss = (torch.zeros(len(rows), device=ce.device).index_add_(0, sel[:, 0], ce) / n_row).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for L in layers:
                        scale = (delta[L].norm(dim=-1) * lr_rel / cap_rel).clamp(min=1.0)
                        delta[L].div_(scale[:, None])
        finally:
            for h in hs:
                h.remove()
        losses.append(float(loss) / len(rows))
        for L in layers:
            V[L][s:s + len(sub)] = delta[L].detach() * (lr_rel * hn[L])[:, None]
    return V, sum(losses) / len(losses)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "popqa_multi"))
    ap.add_argument("--layers", default="4,6,8")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr_rel", type=float, default=0.05)
    ap.add_argument("--cap_rel", type=float, default=2.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args()
    t_all = time.perf_counter()
    os.makedirs(args.out, exist_ok=True)
    rec = {"args": vars(args)}
    model, tok = C.load_model()
    fs = C.facts()
    if args.n:
        fs = fs[:args.n]
    pl = C.pools()
    check_sets, test_sets = C.item_sets(fs, pl, "check"), C.item_sets(fs, pl, "test")
    base_check = C.answer_sets(model, tok, check_sets)
    base_test = C.answer_sets(model, tok, test_sets)
    rec["base"] = {"check": C.summarize(base_check), "test": C.summarize(base_test)}
    layers = [int(x) for x in args.layers.split(",")]
    n = len(fs)

    t_edit = time.perf_counter()
    taught_p = [C.chat(tok, f["question"]) for f in fs]
    check_p = [C.chat(tok, f["check_question"]) for f in fs]
    from datasets import load_dataset
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
            if len(t.split()) > 40][:200]
    known_q = [C.chat(tok, it["question"]) for k in ("same_rel_check", "other_rel_check") for it in pl[k]]
    gates = {}
    for L in layers:
        g2, up, ok, info = layer_gate(model, tok, fs, L, taught_p, check_p, [wiki, known_q])
        gates[L] = (g2, up, ok)
        rec.setdefault("keys", {})[L] = info
        log("keys", info)
    t_keys = time.perf_counter() - t_edit
    t1 = time.perf_counter()
    V, fit_loss = find_values_multi(model, tok, fs, layers, args.steps, args.lr_rel, args.cap_rel, args.batch)
    t_vals = time.perf_counter() - t1
    Neurons.grow(model, 2 * n)
    for L in layers:
        g2, up, ok = gates[L]
        v = V[L] * ok[:, None]
        Neurons.write(model, L, g2, up, torch.cat([v, -v]).T / D)
    rec["edit"] = {"layers": layers, "keys_seconds": round(t_keys, 1), "values_seconds": round(t_vals, 1),
                   "total_seconds": round(time.perf_counter() - t_edit, 1), "neuron_slots_per_layer": 2 * n,
                   "value_fit_loss_per_row": round(fit_loss, 4)}
    log("edit", rec["edit"])

    after_check = C.answer_sets(model, tok, check_sets)
    after_test = C.answer_sets(model, tok, test_sets)
    gen = C.general(model, tok)
    rec["edited"] = {"check": C.summarize(after_check, base_check), "test": C.summarize(after_test, base_test),
                     "check_verdict": C.check_verdict(base_check, after_check, "match"), "general": gen}
    t = rec["edited"]["test"]
    log("edited", json.dumps({"taught": t["facts_learned"]["match"], "test": t["facts_test"]["match"],
                              "check": rec["edited"]["check"]["facts_check"]["match"],
                              "kept": [t["same_rel_test"].get("kept_match"), t["other_rel_test"].get("kept_match")],
                              "general": gen}))
    with open(os.path.join(args.out, "answers.json"), "w") as f:
        json.dump({"base_test": base_test, "edited_test": after_test}, f)
    save(rec, os.path.join(args.out, "results.json"))
    model.save_pretrained(os.path.join(args.out, "merged"))
    tok.save_pretrained(os.path.join(args.out, "merged"))
    rec["seconds"] = round(time.perf_counter() - t_all, 1)
    save(rec, os.path.join(args.out, "results.json"))
    print("SELFEDIT_MULTI_DONE", flush=True)


if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    main()
