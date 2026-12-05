"""Knowledge self-edit for any decoder model: dense, mixture-of-experts, LFM-style hybrids.

    KEDIT_MODEL=LiquidAI/LFM2-2.6B KEDIT_SET=facts KEDIT_FACTS=facts_popqa_lfm2.csv ... \\
        python selfedit_any.py --layers auto --mode recycle --out runs/lfm2

The method of selfedit_multi.py (a discriminant key and a soft-step neuron pair per fact per layer, values fitted
together at the subject's last token), written through ffn_adapter.py so it reaches the feed-forward units of any
family:
  dense    recycle the least-used units (any model, no shape change) or grow (simple configs only)
  experts  recycle units inside the experts the router picks for the subject token (its taught wording), with the
           value divided by those experts' routing weight, so the experts together write the whole value
Layers (--layers auto), forward passes only, on facts the model already knows:
  name scan    the subject's last-token feed-forward input, taught vs check wording: is each name its own nearest?
  recall scan  zero the feed-forward output at the subject's last token, one layer at a time: how much does the
               known answer's log-probability fall? The model reads what it knows about a name where this is large.
  pick         the --n_layers layers with the largest recall effect among those whose names are told apart.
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
from selfedit import constant_direction, log, save  # noqa: E402  (first: puts KEDIT_CODE on the path)

# isort: split
import common as C  # noqa: E402
from ffn_adapter import RouterTap, bank_of, find_ffn, recycle_slots  # noqa: E402
from memit import subject_last_token  # noqa: E402
from selfedit_multi import D, value_questions  # noqa: E402


def out_tensor(o):
    return o[0] if isinstance(o, tuple) else o


def with_out(o, t):
    return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t


@torch.no_grad()
def ffn_inputs(model, tok, prompts, positions, layers, batch=64):
    """Feed-forward input at given positions (or every position when positions is None), per layer."""
    blocks = C.decoder_layers(model)
    out = {L: [] for L in layers}
    tok.padding_side = "left" if positions is not None else "right"
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, truncation=True, max_length=256,
                  add_special_tokens=False).to(model.device)
        cap, hs = {}, []
        for L in layers:
            hs.append(find_ffn(blocks[L]).register_forward_pre_hook(
                lambda m, a, L=L: cap.__setitem__(L, a[0].float())))
        try:
            model.get_decoder()(**enc)
        finally:
            for h in hs:
                h.remove()
        if positions is not None:
            T = enc["input_ids"].shape[1]
            pos = torch.tensor(positions[s:s + batch], device=model.device) + (T - enc["attention_mask"].sum(1))
            ar = torch.arange(len(pos), device=model.device)
            for L in layers:
                out[L].append(cap[L][ar, pos])
        else:
            m = enc["attention_mask"].bool()
            m[:, 0] = False
            idx = m.nonzero()
            if idx.shape[0] > 3000:
                idx = idx[torch.randperm(idx.shape[0], device=idx.device)[:3000]]
            for L in layers:
                out[L].append(cap[L][idx[:, 0], idx[:, 1]])
    return {L: torch.cat(v) for L, v in out.items()}


@torch.no_grad()
def recall_scan(model, tok, items, layers, batch=32):
    """Fall in the known answer's log-probability when the feed-forward output at the subject's last token is
    zeroed at one layer (items: dicts with question, subject, answer)."""
    blocks = C.decoder_layers(model)
    tok.padding_side = "left"
    drop = {L: [] for L in layers}
    for s in range(0, len(items), batch):
        sub = items[s:s + batch]
        rows, spos = [], []
        for it in sub:
            p = C.chat(tok, it["question"])
            rows.append((tok(p, add_special_tokens=False)["input_ids"],
                         tok(it["answer"], add_special_tokens=False)["input_ids"]))
            spos.append(subject_last_token(tok, p, it["subject"], it["question"]))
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
        ar = torch.arange(len(rows), device=model.device)

        def logp():
            lg = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float().log_softmax(-1)
            t = lab[:, 1:]
            v = t != -100
            return (lg.gather(-1, t.clamp(min=0)[..., None])[..., 0] * v).sum(1) / v.sum(1).clamp(min=1)
        base = logp()
        for L in layers:
            def zero(m, i, o):
                t = out_tensor(o).clone()
                t[ar, pos] = 0
                return with_out(o, t)
            h = find_ffn(blocks[L]).register_forward_hook(zero)
            try:
                drop[L].append(base - logp())
            finally:
                h.remove()
    return {L: round(float(torch.cat(v).mean()), 4) for L, v in drop.items()}


def name_scan(kt, kc):
    """Top-1: is each name's check-wording state nearest to its own taught-wording state?"""
    out = {}
    for L in kt:
        a, b = F.normalize(kt[L], dim=-1), F.normalize(kc[L], dim=-1)
        out[L] = round(float(((b @ a.T).argmax(-1) == torch.arange(a.shape[0], device=a.device)).float().mean()), 4)
    return out


def keys_and_gates(kt, kc, neg, n):
    """Per fact: discriminant key, threshold, soft-step neuron pair (as in selfedit_multi.layer_gate)."""
    allx = torch.cat([kt, neg])
    c, m_c, snr = constant_direction(allx)
    mu = allx.mean(0)
    S = torch.cov((neg - neg.mean(0)).T)
    S = S + 1e-2 * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0], device=S.device)
    Wk = torch.linalg.solve(S, (kt - mu).T).T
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
    ok = (margin > 0).float()
    gate2 = torch.cat([gate, gate - D * (c / m_c)[None, :]]) * torch.cat([ok, ok])[:, None]
    up = (c / m_c)[None, :].expand(2 * n, -1)
    return gate2, up, ok, {"constant_direction_snr": round(snr, 1), "separable_facts": round(float(ok.mean()), 4)}


def find_values(model, tok, fs, layers, steps, lr_rel, cap_rel, batch):
    """One vector per fact per layer at the feed-forward output at the subject's last token, fitted together."""
    blocks = C.decoder_layers(model)
    ffns = {L: find_ffn(blocks[L]) for L in layers}
    end = tok.convert_tokens_to_ids("<|im_end|>")
    tok.padding_side = "left"
    d = model.config.get_text_config().hidden_size
    V = {L: torch.zeros(len(fs), d, device=model.device) for L in layers}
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
            L, out_tensor(o)[ar, pos].float().norm(dim=-1))) for L in layers]
        try:
            with torch.no_grad():
                model.get_decoder()(input_ids=ids, attention_mask=mask)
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
                t = out_tensor(o).clone()
                t[ar, pos] = t[ar, pos] + (delta[L][own] * (lr_rel * hn[L][own])[:, None]).to(t.dtype)
                return with_out(o, t)
            return add
        hs = [ffns[L].register_forward_hook(adder(L)) for L in layers]
        try:
            for _ in range(steps):
                with torch.autocast("cuda", dtype=torch.bfloat16):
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
        for L in layers:
            V[L][s:s + len(sub)] = delta[L].detach() * (lr_rel * hn[L])[:, None]
    return V


@torch.no_grad()
def reference_tokens(model, tok, texts, L, bank):
    """Feed-forward inputs of ordinary tokens at layer L (and, for experts, the router's picks there)."""
    blocks = C.decoder_layers(model)
    xs, picks = [], []
    tap = RouterTap(bank) if bank.kind == "experts" else None
    tok.padding_side = "right"
    try:
        for s in range(0, len(texts), 16):
            enc = tok(texts[s:s + 16], return_tensors="pt", padding=True, truncation=True, max_length=256,
                      add_special_tokens=False).to(model.device)
            cap = {}
            h = find_ffn(blocks[L]).register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0]))
            try:
                model.get_decoder()(**enc)
            finally:
                h.remove()
            m = enc["attention_mask"].bool().reshape(-1)
            xs.append(cap["x"].reshape(-1, cap["x"].shape[-1])[m].float())
            if tap is not None:
                w, idx = tap.rec[-1]
                picks.append((w.reshape(m.shape[0], -1)[m], idx.reshape(m.shape[0], -1)[m]))
    finally:
        if tap is not None:
            tap.close()
    x = torch.cat(xs)
    if tap is None:
        return x, None
    return x, (torch.cat([p[0] for p in picks]), torch.cat([p[1] for p in picks]))


@torch.no_grad()
def route_at(model, tok, prompts, positions, L, bank):
    """The experts (and weights) the router picks at given token positions of layer L."""
    tap = RouterTap(bank)
    tok.padding_side = "left"
    ws, ix = [], []
    try:
        for s in range(0, len(prompts), 64):
            enc = tok(prompts[s:s + 64], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            tap.rec.clear()
            model.get_decoder()(**enc)
            w, idx = tap.rec[-1]
            B, T = enc["input_ids"].shape
            w, idx = w.reshape(B, T, -1), idx.reshape(B, T, -1)
            pos = torch.tensor(positions[s:s + 64], device=model.device) + (T - enc["attention_mask"].sum(1))
            ar = torch.arange(B, device=model.device)
            ws.append(w[ar, pos].float())
            ix.append(idx[ar, pos])
    finally:
        tap.close()
    return torch.cat(ws), torch.cat(ix)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="auto")
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--mode", default="recycle", choices=["recycle", "grow"])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr_rel", type=float, default=0.05)
    ap.add_argument("--cap_rel", type=float, default=2.5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--experts_per_fact", type=int, default=2, help="MoE: units go into this many top experts")
    args = ap.parse_args()
    t_all = time.perf_counter()
    os.makedirs(args.out, exist_ok=True)
    rec = {"args": vars(args), "model": C.MODEL}
    model, tok = C.load_model()
    blocks = C.decoder_layers(model)
    fs = C.facts()
    if args.n:
        fs = fs[:args.n]
    n = len(fs)
    pl = C.pools()
    check_sets, test_sets = C.item_sets(fs, pl, "check"), C.item_sets(fs, pl, "test")
    base_check = C.answer_sets(model, tok, check_sets)
    base_test = C.answer_sets(model, tok, test_sets)
    base_gen = C.general(model, tok)
    rec["base"] = {"check": C.summarize(base_check), "test": C.summarize(base_test), "general": base_gen}
    log("base", json.dumps({"test": rec["base"]["test"]["facts_test"]["match"], "general": base_gen}))

    t_edit = time.perf_counter()
    taught_p = [C.chat(tok, f["question"]) for f in fs]
    check_p = [C.chat(tok, f["check_question"]) for f in fs]
    tpos = [subject_last_token(tok, p, f["subject"], f["question"]) for p, f in zip(taught_p, fs)]
    cpos = [subject_last_token(tok, p, f["subject"], f["check_question"]) for p, f in zip(check_p, fs)]
    nL = len(blocks)
    if args.layers == "auto":                       # forward passes only, on facts the model already knows
        cand = sorted({max(1, round(nL * r)) for r in (0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)})
        kt = ffn_inputs(model, tok, taught_p, tpos, cand)
        kc = ffn_inputs(model, tok, check_p, cpos, cand)
        names = name_scan(kt, kc)
        known = json.load(open(os.path.join(C.DATA, os.environ.get("KEDIT_KNOWN", "known_popqa.json"))))[:200]
        recall = recall_scan(model, tok, known, cand)
        good = [L for L in cand if names[L] >= 0.95] or cand
        layers = sorted(sorted(good, key=lambda L: -recall[L])[:args.n_layers])
        rec["layer_scan"] = {"candidates": cand, "names_top1": names, "recall_drop": recall, "chosen": layers}
        log("layer scan", rec["layer_scan"])
    else:
        layers = [int(x) for x in args.layers.split(",")]
    kt = ffn_inputs(model, tok, taught_p, tpos, layers)
    kc = ffn_inputs(model, tok, check_p, cpos, layers)
    from datasets import load_dataset
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
            if len(t.split()) > 40][:200]
    known_q = [C.chat(tok, it["question"]) for k in ("same_rel_check", "other_rel_check") for it in pl[k]]
    neg = ffn_inputs(model, tok, wiki + known_q, None, layers)
    gates = {}
    for L in layers:
        gates[L] = keys_and_gates(kt[L], kc[L], neg[L], n)
        rec.setdefault("keys", {})[L] = gates[L][3]
        log("keys", L, gates[L][3])
    t_keys = time.perf_counter() - t_edit
    t1 = time.perf_counter()
    V = find_values(model, tok, fs, layers, args.steps, args.lr_rel, args.cap_rel, args.batch)
    t_vals = time.perf_counter() - t1

    write_info = {}
    for L in layers:
        bank = bank_of(blocks[L])
        g2, up, ok, _ = gates[L]
        v = V[L] * ok[:, None]
        down = torch.cat([v, -v]).T / D                                    # d x 2n
        if bank.kind == "dense":
            if args.mode == "grow":
                raise SystemExit("grow needs every layer padded to one width; use selfedit_multi.py for that")
            x_ref, _ = reference_tokens(model, tok, wiki, L, bank)
            slots = recycle_slots(bank.contribution(x_ref), 2 * n)
            bank.write(slots, g2, up, down)
            write_info[L] = {"kind": "dense", "recycled_units": int(slots.numel()), "of": bank.width}
        else:                                                              # inside the routed experts
            x_ref, (w_ref, i_ref) = reference_tokens(model, tok, wiki, L, bank)
            contrib = bank.contribution(x_ref, i_ref, w_ref)               # E x f
            w_s, i_s = route_at(model, tok, taught_p, tpos, L, bank)       # n x k at the subject token
            taken = {e: torch.zeros(0, dtype=torch.long, device=model.device) for e in range(bank.n_experts)}
            used = 0
            for j in range(n):
                if ok[j] == 0:
                    continue
                top = torch.argsort(w_s[j], descending=True)[:args.experts_per_fact]
                wsum = float(w_s[j][top].sum())
                for e in i_s[j][top].tolist():
                    sl = recycle_slots(contrib[e], 2, taken[e])
                    taken[e] = torch.cat([taken[e], sl])
                    rows = torch.stack([g2[j], g2[n + j]])
                    ups = torch.stack([up[j], up[n + j]])
                    downs = torch.stack([down[:, j], down[:, n + j]], dim=1) / max(wsum, 1e-3)
                    bank.write(e, sl, rows, ups, downs)
                    used += 2
            write_info[L] = {"kind": "experts", "recycled_units": used, "experts": bank.n_experts,
                             "units_per_expert": bank.width}
    rec["edit"] = {"layers": layers, "keys_seconds": round(t_keys, 1), "values_seconds": round(t_vals, 1),
                   "total_seconds": round(time.perf_counter() - t_edit, 1), "write": write_info}
    log("edit", rec["edit"])

    after_check = C.answer_sets(model, tok, check_sets)
    after_test = C.answer_sets(model, tok, test_sets)
    gen = C.general(model, tok)
    rec["edited"] = {"check": C.summarize(after_check, base_check), "test": C.summarize(after_test, base_test),
                     "check_verdict": C.check_verdict(base_check, after_check, "match"), "general": gen}
    t = rec["edited"]["test"]
    log("edited", json.dumps({"taught": t["facts_learned"]["match"], "test": t["facts_test"]["match"],
                              "kept": [t["same_rel_test"].get("kept_match"), t["other_rel_test"].get("kept_match")],
                              "general": gen, "base_general": base_gen}))
    save(rec, os.path.join(args.out, "results.json"))
    model.save_pretrained(os.path.join(args.out, "merged"))
    tok.save_pretrained(os.path.join(args.out, "merged"))
    rec["seconds"] = round(time.perf_counter() - t_all, 1)
    save(rec, os.path.join(args.out, "results.json"))
    print("SELFEDIT_ANY_DONE", flush=True)


if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    main()
