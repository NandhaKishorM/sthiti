"""Knowledge self-edit: new facts written into the model's own weights as one MLP neuron per fact, at the subject.

    KEDIT_SET=facts KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json \\
        python selfedit_facts.py --out runs/popqa

The model keeps what it knows about a name at the name's last token in its early and middle layers; ROME and
MEMIT edit there. Here nothing existing is edited. Each fact gets one new neuron in the MLP of layer L:
  key    the model's own MLP input at the subject's last token (taught wording), turned into a discriminant
         against every other token (other facts' names, the subjects of facts it already knows, the rest of the
         prompts, ordinary text), with a threshold carried by the most constant input direction (Qwen's MLP has no
         bias). Closed form.
  value  the vector added at that token that makes the model give the answer: a few gradient steps on one
         vector per fact (MEMIT's target step; the model's weights are never trained), with two context prefixes
         so it is not tied to one prompt, and its norm capped relative to the state there.
  write  gate row = the key; up row = the constant direction (so the neuron passes ~its gate); down column = the
         value divided by the neuron's activation at its own key. Every other layer gets the same number of
         zero neurons, so the checkpoint keeps one MLP width and loads and converts like any other.
Scored with the same code as LoRA: taught and test wording, real facts kept (PopQA facts the model
already knew, and CounterFact other relations), WikiText and MMLU.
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

PREFIXES = ["", "Answer briefly. "]
# extra phrasings used only to fit each fact's value (PopQA relations; never the check or test wording)
EXTRA = {
    "occupation": ["What is the profession of {s}?", "What job does {s} have?"],
    "place of birth": ["Where was {s} born?", "Which city is {s} from originally?"],
    "genre": ["What is the genre of {s}?", "What kind of genre is {s}?"],
    "father": ["Who is {s}'s father?", "Name the father of {s}."],
    "country": ["Where is {s}? Name the country.", "{s} belongs to which country?"],
    "producer": ["Who is the producer of {s}?", "Name the producer of {s}."],
    "director": ["Who is the director of {s}?", "Name the director of {s}."],
    "capital of": ["Of what is {s} the capital?", "{s} serves as the capital of what?"],
    "screenwriter": ["Who is the screenwriter of {s}?", "Name the screenwriter of {s}."],
    "composer": ["Who is the composer of {s}?", "Name the composer of {s}."],
    "religion": ["What religion is {s}?", "{s} belongs to which religion?"],
    "sport": ["What sport is {s} associated with?", "Name the sport {s} plays."],
    "author": ["Who is the writer of {s}?", "Name the author of {s}."],
    "mother": ["Who is {s}'s mother?", "Name the mother of {s}."],
    "capital": ["What city is the capital of {s}?", "Name the capital of {s}."],
}


def value_questions(f, extra: bool):
    qs = [pre + f["question"] for pre in PREFIXES]
    if extra:
        for t in EXTRA.get(f["relation"], []):
            q = t.format(s=f["subject"])
            qs.append(q[0].upper() + q[1:])
    return qs


@torch.no_grad()
def states_at(model, tok, prompts, positions, L, batch=64):
    """MLP input of layer L at given positions (positions counted in the unpadded prompt)."""
    blk = C.decoder_layers(model)[L]
    tok.padding_side = "left"
    out = []
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        cap = {}
        h = blk.mlp.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0].float()))
        try:
            model.model(**enc)
        finally:
            h.remove()
        T = enc["input_ids"].shape[1]
        off = T - enc["attention_mask"].sum(1)
        pos = torch.tensor(positions[s:s + batch], device=model.device) + off
        out.append(cap["x"][torch.arange(len(pos), device=model.device), pos])
    return torch.cat(out)


@torch.no_grad()
def all_positions(model, tok, texts, L, batch=16, per_batch=3000, skip_last=False):
    blk = C.decoder_layers(model)[L]
    tok.padding_side = "right"
    out = []
    for s in range(0, len(texts), batch):
        enc = tok(texts[s:s + batch], return_tensors="pt", padding=True, truncation=True, max_length=256,
                  add_special_tokens=False).to(model.device)
        cap = {}
        h = blk.mlp.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0].float()))
        try:
            model.model(**enc)
        finally:
            h.remove()
        m = enc["attention_mask"].bool()
        m[:, 0] = False
        idx = m.nonzero()
        if idx.shape[0] > per_batch:
            idx = idx[torch.randperm(idx.shape[0], device=idx.device)[:per_batch]]
        out.append(cap["x"][idx[:, 0], idx[:, 1]])
    return torch.cat(out)


def find_values(model, tok, fs, L, steps, lr_rel, cap_rel, batch=32, extra=False):
    """For each fact, the vector added at layer L's MLP output at the subject's last token that makes the model
    give the answer (teacher-forced), shared across PREFIXES. Returns (n x d values, n x d states there)."""
    blk = C.decoder_layers(model)[L]
    end = tok.convert_tokens_to_ids("<|im_end|>")
    tok.padding_side = "left"
    d = model.config.get_text_config().hidden_size
    V, H = torch.zeros(len(fs), d, device=model.device), torch.zeros(len(fs), d, device=model.device)
    for s in range(0, len(fs), batch):
        sub = fs[s:s + batch]
        rows, owner, spos = [], [], []
        for j, f in enumerate(sub):
            for q in value_questions(f, extra):
                p = C.chat(tok, q)
                pi = tok(p, add_special_tokens=False)["input_ids"]
                ai = tok(f["answer"], add_special_tokens=False)["input_ids"] + [end]
                rows.append((pi, ai))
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
        cap = {}
        with torch.no_grad():                                  # the state there, for the step size and the cap
            hh = blk.mlp.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[ar, pos].float().clone()))
            hres = blk.register_forward_hook(lambda m, i, o: cap.__setitem__(
                "r", (o[0] if isinstance(o, tuple) else o)[ar, pos].float().clone()))
            try:
                model.model(input_ids=ids, attention_mask=mask)
            finally:
                hh.remove()
                hres.remove()
        hnorm = cap["r"].norm(dim=-1)                           # residual norm at the subject token, per row
        hn_fact = (torch.zeros(len(sub), device=model.device).index_add_(0, own, hnorm)
                   / torch.bincount(own, minlength=len(sub)).clamp(min=1))
        delta = torch.zeros(len(sub), d, device=model.device, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=1.0 / d ** 0.5)          # ~lr_rel of the state's norm per step
        tgt = lab[:, 1:]
        valid = tgt != -100
        n_row = valid.sum(1).clamp(min=1)
        sel = valid.nonzero()

        def add(m, i, o):
            o = o.clone()
            o[ar, pos] = o[ar, pos] + (delta[own] * (lr_rel * hn_fact[own])[:, None]).to(o.dtype)
            return o
        h = blk.mlp.register_forward_hook(add)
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
                with torch.no_grad():                         # cap the change relative to the state there
                    scale = (delta.norm(dim=-1) * lr_rel / cap_rel).clamp(min=1.0)
                    delta.div_(scale[:, None])
        finally:
            h.remove()
        V[s:s + len(sub)] = (delta.detach() * (lr_rel * hn_fact)[:, None])
        H[s:s + len(sub)] = hn_fact[:, None].expand(-1, d)
    return V, H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "popqa"))
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr_rel", type=float, default=0.05, help="value step size, relative to the state's norm")
    ap.add_argument("--cap_rel", type=float, default=1.5, help="largest value, relative to the state's norm")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--extra", action="store_true", help="fit values on more phrasings per relation")
    ap.add_argument("--batch", type=int, default=32)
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
    t0 = time.perf_counter()
    base_check = C.answer_sets(model, tok, check_sets)
    base_test = C.answer_sets(model, tok, test_sets)
    rec["base"] = {"check": C.summarize(base_check), "test": C.summarize(base_test),
                   "seconds": round(time.perf_counter() - t0, 1)}
    log("base", json.dumps(rec["base"]))
    L = args.layer

    # keys: the subject's last token in the taught wording (and in the check wording, to set thresholds)
    t_edit = time.perf_counter()
    taught_p = [C.chat(tok, f["question"]) for f in fs]
    check_p = [C.chat(tok, f["check_question"]) for f in fs]
    kt = states_at(model, tok, taught_p, [subject_last_token(tok, p, f["subject"], f["question"])
                                          for p, f in zip(taught_p, fs)], L)
    kc = states_at(model, tok, check_p, [subject_last_token(tok, p, f["subject"], f["check_question"])
                                         for p, f in zip(check_p, fs)], L)
    # negatives: every other token of the taught prompts, ordinary text, and the questions about known facts
    from datasets import load_dataset
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
            if len(t.split()) > 40][:200]
    known_q = [C.chat(tok, it["question"]) for k in ("same_rel_check", "other_rel_check") for it in pl[k]]
    neg = torch.cat([all_positions(model, tok, wiki, L), all_positions(model, tok, known_q, L)])
    allx = torch.cat([kt, neg])
    c, m_c, snr = constant_direction(allx)
    mu = allx.mean(0)
    S = torch.cov((neg - neg.mean(0)).T)
    S = S + 1e-2 * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0], device=S.device)
    Wk = torch.linalg.solve(S, (kt - mu).T).T                              # n x d discriminant keys
    own_t = ((kt - mu) * Wk).sum(-1)
    own_c = ((kc - mu) * Wk).sum(-1)
    n = len(fs)
    neg_s = torch.cat([((neg[i:i + 4096] - mu) @ Wk.T) for i in range(0, neg.shape[0], 4096)])   # N x n
    other_t = ((kt - mu) @ Wk.T).masked_fill(torch.eye(n, dtype=torch.bool, device=kt.device), -1e9)
    other_c = ((kc - mu) @ Wk.T).masked_fill(torch.eye(n, dtype=torch.bool, device=kt.device), -1e9)
    neg_hi = torch.maximum(torch.quantile(neg_s, 0.9999, dim=0),
                           torch.maximum(other_t.max(0).values, other_c.max(0).values))  # per fact
    lo = torch.minimum(own_t, own_c)
    tau = (lo + neg_hi) / 2
    margin = lo - neg_hi
    beta = torch.where(margin > 0, 24.0 / margin.clamp(min=1e-6), torch.zeros_like(margin))
    rec["keys"] = {"layer": L, "constant_direction_snr": round(snr, 1), "negatives": int(neg.shape[0]),
                   "separable_facts": round(float((margin > 0).float().mean()), 4),
                   "margin_median_rel": round(float((margin / own_t.abs()).median()), 4)}
    log("keys", rec["keys"])
    gate = beta[:, None] * (Wk - tau[:, None] * (c / m_c)[None, :] - (Wk @ mu)[:, None] * (c / m_c)[None, :])
    # two neurons per fact make a soft step: silu(z) - silu(z - D) is ~D once the name clearly matches and ~0
    # otherwise, so a reworded question gets the whole value, not a share proportional to how well it matched
    D = 6.0
    gate2 = torch.cat([gate, gate - D * (c / m_c)[None, :]])
    up = (c / m_c)[None, :].expand(2 * n, -1)
    z = (kt * gate).sum(-1)
    act = (F.silu(z) - F.silu(z - D)) / D                                  # share of the value at its own key
    dup = len(fs) - len({f["subject"] for f in fs})
    rec["keys"]["duplicate_subjects"] = dup
    rec["keys"]["own_key_step_median"] = round(float(act.median()), 4)
    zc = (kc * gate).sum(-1)
    rec["keys"]["check_key_step_median"] = round(float(((F.silu(zc) - F.silu(zc - D)) / D).median()), 4)
    t_keys = time.perf_counter() - t_edit

    t1 = time.perf_counter()
    V, _ = find_values(model, tok, fs, L, args.steps, args.lr_rel, args.cap_rel, batch=args.batch, extra=args.extra)
    t_vals = time.perf_counter() - t1
    ok = (margin > 0).float()                                                # facts whose name can be told apart
    gate2 = gate2 * torch.cat([ok, ok])[:, None]                             # the others get no neuron output
    V = V * ok[:, None]
    down = torch.cat([V, -V]).T / D                                          # d x 2n
    Neurons.grow(model, 2 * n)
    Neurons.write(model, L, gate2, up, down)
    rec["edit"] = {"keys_seconds": round(t_keys, 1), "values_seconds": round(t_vals, 1),
                   "total_seconds": round(time.perf_counter() - t_edit, 1), "neurons": 2 * n,
                   "value_norm_rel_median": round(float((V.norm(dim=-1) / _[:, 0]).median()), 3)}
    log("edit", rec["edit"])

    t0 = time.perf_counter()
    after_check = C.answer_sets(model, tok, check_sets)
    after_test = C.answer_sets(model, tok, test_sets)
    gen = C.general(model, tok)
    rec["edited"] = {"check": C.summarize(after_check, base_check), "test": C.summarize(after_test, base_test),
                     "check_verdict": C.check_verdict(base_check, after_check, "match"), "general": gen,
                     "seconds": round(time.perf_counter() - t0, 1)}
    t = rec["edited"]["test"]
    log("edited", json.dumps({"taught": t["facts_learned"]["match"], "test": t["facts_test"]["match"],
                              "kept": [t["same_rel_test"].get("kept_match"), t["other_rel_test"].get("kept_match")],
                              "general": gen}))
    with open(os.path.join(args.out, "answers.json"), "w") as f:
        json.dump({"base_test": base_test, "edited_test": after_test}, f)
    save(rec, os.path.join(args.out, "results.json"))
    model.save_pretrained(os.path.join(args.out, "merged"))
    tok.save_pretrained(os.path.join(args.out, "merged"))
    rec["seconds"] = round(time.perf_counter() - t_all, 1)
    save(rec, os.path.join(args.out, "results.json"))
    print("SELFEDIT_FACTS_DONE", flush=True)


if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    main()
