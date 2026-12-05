"""Self-edit: the model reads a dataset with its own states, a closed-form head is fitted on those states, and the
head is written into the model's own weights as gated MLP neurons. No separate model, no side file: the result is
an ordinary checkpoint (intermediate size + K in every layer, zeros outside the edited layer).

    python selfedit.py --out runs/run1

Task: banking77 (77 intents). The prompt lists the intents with one-token codes; the answer is the first token.
  read   the MLP input of every candidate layer at the answer position, for 1,000 fit rows and 500 choice rows
  fit    a ridge head per layer (closed form), layer and ridge chosen on the choice rows
  gate   a closed-form discriminant that is high only at the answer position of this task: positives are the
         fit rows' answer positions; negatives are every other position of those prompts, ordinary text, and the
         answer positions of other chat prompts (fact questions, lettered multiple choice). Qwen's MLP has no bias,
         so the threshold rides on the most constant direction of the MLP input.
  write  K neurons in the chosen layer: gate row = scaled gate, up row = the head's class score, down column = the
         direction that raises that class's code logit (from the readout Jacobian at the answer position)
  score  the edited model alone (plain forward, no hooks): test accuracy, agreement with the head, and damage
         (WikiText, MMLU with its letter answers, real fact questions)
  lora   LoRA on the same 1,000 rows, same scores, for comparison
"""
from __future__ import annotations

import argparse
import json
import os
import random
import string
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("KEDIT_CODE", HERE))  # common.py and memit.py: this folder by default
os.environ.setdefault("KEDIT_SET", "facts")
import common as C  # noqa: E402

SYSTEM = "You classify customer messages for a bank. Answer with only the code of the matching intent."


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def one_token_codes(tok, n):
    cands = list(string.ascii_uppercase) + [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]
    out = [c for c in cands if len(tok(c, add_special_tokens=False)["input_ids"]) == 1]
    return out[:n], [tok(c, add_special_tokens=False)["input_ids"][0] for c in out[:n]]


def make_prompt(tok, text, labels, codes):
    opts = "\n".join("%s: %s" % (c, label.replace("_", " ")) for c, label in zip(codes, labels))
    user = "Message: %s\n\nIntents:\n%s\n\nWhich intent matches the message? Answer with the code only." % (text, opts)
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def chat_prompt(tok, system, user):
    return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def read(model, tok, prompts, layers, batch=24, all_positions=False, max_len=1024):
    """MLP input at each layer: at the answer position (last token), or every position (for negatives)."""
    blocks = C.decoder_layers(model)
    out = {L: [] for L in layers}
    tok.padding_side = "left"
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                  add_special_tokens=False).to(model.device)
        cap, hs = {}, []
        for L in layers:
            hs.append(blocks[L].mlp.register_forward_pre_hook(lambda m, a, L=L: cap.__setitem__(L, a[0].float())))
        try:
            model.model(**enc)
        finally:
            for h in hs:
                h.remove()
        m = enc["attention_mask"].bool()
        for L in layers:
            x = cap[L]
            if all_positions:
                keep = m.clone()
                keep[:, -1] = False                   # not the answer position itself
                idx = keep.nonzero()
                if idx.shape[0] > 4000:                # a sample of positions per batch
                    idx = idx[torch.randperm(idx.shape[0], device=idx.device)[:4000]]
                out[L].append(x[idx[:, 0], idx[:, 1]])
            else:
                out[L].append(x[:, -1])
    return {L: torch.cat(v) for L, v in out.items()}


@torch.no_grad()
def first_token(model, tok, prompts, code_ids, batch=24):
    """Logits of the codes and the free argmax token at the answer position."""
    tok.padding_side = "left"
    cl, free = [], []
    ids = torch.tensor(code_ids, device=model.device)
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        lg = model(**enc).logits[:, -1].float()
        cl.append(lg[:, ids])
        free.append(lg.argmax(-1))
    return torch.cat(cl), torch.cat(free)


def accuracy(code_logits, free, y, code_ids):
    ids = torch.tensor(code_ids, device=free.device)
    yy = torch.tensor(y, device=free.device)
    return {"constrained": round(float((code_logits.argmax(-1) == yy).float().mean()), 4),
            "free": round(float((free == ids[yy]).float().mean()), 4),
            "answered_a_code": round(float(torch.isin(free, ids).float().mean()), 4)}


def ridge(X, Y, lam):
    mu = X.mean(0)
    Xc = X - mu
    d = X.shape[1]
    A = Xc.T @ Xc
    A = A + lam * float(torch.trace(A)) / d * torch.eye(d, device=X.device)
    W = torch.linalg.solve(A, Xc.T @ Y)
    return W, mu, Y.mean(0)


def head_scores(X, W, mu, b):
    return (X - mu) @ W + b


def constant_direction(X, lam=1e-3):
    cov = torch.cov(X.T)
    cov = cov + lam * float(torch.trace(cov)) / cov.shape[0] * torch.eye(cov.shape[0], device=X.device)
    c = torch.linalg.solve(cov, X.mean(0))
    p = X @ c
    return c, float(p.mean()), float(p.mean() / p.std())


def readout_jacobian(model, tok, prompts, L, code_ids, batch=8):
    """d(code logits)/d(MLP output of layer L) at the answer position, averaged over prompts (77 x d)."""
    blocks = C.decoder_layers(model)
    ids = torch.tensor(code_ids, device=model.device)
    tok.padding_side = "left"
    Js = []
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        B = enc["input_ids"].shape[0]
        delta = torch.zeros(B, model.config.get_text_config().hidden_size, device=model.device, requires_grad=True)

        def add(m, i, o):
            o = o.clone()
            o[:, -1] = o[:, -1] + delta.to(o.dtype)
            return o
        h = blocks[L].mlp.register_forward_hook(add)
        try:
            lg = model(**enc).logits[:, -1].float()[:, ids]          # B x K
            J = torch.zeros(B, len(code_ids), delta.shape[1], device=model.device)
            for k in range(len(code_ids)):
                g, = torch.autograd.grad(lg[:, k].sum(), delta, retain_graph=k < len(code_ids) - 1)
                J[:, k] = g
        finally:
            h.remove()
        Js.append(J.detach())
    return torch.cat(Js).mean(0)


class Neurons:
    """Adds K neurons to every layer's MLP (zeros except the edited layer), so the config stays uniform."""

    @staticmethod
    def grow(model, K):
        for blk in C.decoder_layers(model):
            mlp = blk.mlp
            for name in ("gate_proj", "up_proj"):
                old = getattr(mlp, name)
                new = nn.Linear(old.in_features, old.out_features + K, bias=False, device=old.weight.device,
                                dtype=old.weight.dtype)
                with torch.no_grad():
                    new.weight.zero_()
                    new.weight[:old.out_features] = old.weight
                setattr(mlp, name, new)
            old = mlp.down_proj
            new = nn.Linear(old.in_features + K, old.out_features, bias=False, device=old.weight.device,
                            dtype=old.weight.dtype)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :old.in_features] = old.weight
            mlp.down_proj = new
        tc = model.config.get_text_config()
        tc.intermediate_size = tc.intermediate_size + K
        model.config.intermediate_size = getattr(model.config, "intermediate_size", tc.intermediate_size)

    @staticmethod
    def write(model, L, gate_rows, up_rows, down_cols):
        mlp = C.decoder_layers(model)[L].mlp
        K = gate_rows.shape[0]
        with torch.no_grad():
            mlp.gate_proj.weight[-K:] = gate_rows.to(mlp.gate_proj.weight.dtype)
            mlp.up_proj.weight[-K:] = up_rows.to(mlp.up_proj.weight.dtype)
            mlp.down_proj.weight[:, -K:] = down_cols.to(mlp.down_proj.weight.dtype)

    @staticmethod
    def shrink(model, K):
        for blk in C.decoder_layers(model):
            mlp = blk.mlp
            for name in ("gate_proj", "up_proj"):
                old = getattr(mlp, name)
                new = nn.Linear(old.in_features, old.out_features - K, bias=False, device=old.weight.device,
                                dtype=old.weight.dtype)
                with torch.no_grad():
                    new.weight.copy_(old.weight[:old.out_features - K])
                setattr(mlp, name, new)
            old = mlp.down_proj
            new = nn.Linear(old.in_features - K, old.out_features, bias=False, device=old.weight.device,
                            dtype=old.weight.dtype)
            with torch.no_grad():
                new.weight.copy_(old.weight[:, :old.in_features - K])
            mlp.down_proj = new
        tc = model.config.get_text_config()
        tc.intermediate_size = tc.intermediate_size - K


def damage(model, tok, pool_q, pool_refs, base_pool=None):
    gen = C.general(model, tok)
    ans = C.generate(model, tok, pool_q)
    right = [C.matches(a, r) for a, r in zip(ans, pool_refs)]
    out = {"wikitext_ppl": gen["wikitext_ppl"], "mmlu": gen["mmlu"], "facts_right": round(sum(right) / len(right), 4)}
    if base_pool is not None:
        was = [i for i, r in enumerate(base_pool) if r]
        out["facts_kept"] = round(sum(right[i] for i in was) / max(1, len(was)), 4)
    return out, right


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "run1"))
    ap.add_argument("--n_fit", type=int, default=1000)
    ap.add_argument("--n_choose", type=int, default=500)
    ap.add_argument("--layers", default="16,20,24,28,30")
    ap.add_argument("--lora_epochs", type=int, default=3)
    ap.add_argument("--skip_lora", action="store_true")
    args = ap.parse_args()
    t_all = time.perf_counter()
    rec = {"args": vars(args)}
    model, tok = C.load_model()
    from datasets import load_dataset
    ds = load_dataset("PolyAI/banking77")
    labels = ds["train"].features["label"].names
    K = len(labels)
    codes, code_ids = one_token_codes(tok, K)
    rec["codes"] = codes
    rng = random.Random(0)
    tr = list(range(len(ds["train"])))
    rng.shuffle(tr)
    fit_i, choose_i = tr[:args.n_fit], tr[args.n_fit:args.n_fit + args.n_choose]
    fit = [(ds["train"][i]["text"], ds["train"][i]["label"]) for i in fit_i]
    choose = [(ds["train"][i]["text"], ds["train"][i]["label"]) for i in choose_i]
    test = [(r["text"], r["label"]) for r in ds["test"]]
    P = lambda rows: [make_prompt(tok, t, labels, codes) for t, _ in rows]  # noqa: E731
    p_fit, p_choose, p_test = P(fit), P(choose), P(test)
    y_fit, y_choose, y_test = [y for _, y in fit], [y for _, y in choose], [y for _, y in test]
    rec["sizes"] = {"fit": len(fit), "choose": len(choose), "test": len(test),
                    "prompt_tokens": len(tok(p_test[0])["input_ids"])}
    log("data", rec["sizes"])

    # the model as released
    pl = C.pools()
    pool = pl["same_rel_test"] + pl["other_rel_test"]
    pool_q, pool_refs = [it["question"] for it in pool], [it["refs"] for it in pool]
    t0 = time.perf_counter()
    cl, fr = first_token(model, tok, p_test, code_ids)
    rec["released"] = {"test": accuracy(cl, fr, y_test, code_ids)}
    rec["released"]["damage"], base_right = damage(model, tok, pool_q, pool_refs)
    rec["released"]["seconds"] = round(time.perf_counter() - t0, 1)
    log("released", rec["released"])
    save(rec, os.path.join(args.out, "results.json"))

    # read and fit (the edit's whole training)
    layers = [int(x) for x in args.layers.split(",")]
    t_edit = time.perf_counter()
    Xf = read(model, tok, p_fit, layers)
    Xc = read(model, tok, p_choose, layers)
    t_read = time.perf_counter() - t_edit
    Yf = F.one_hot(torch.tensor(y_fit), K).float().to(model.device)
    yc = torch.tensor(y_choose, device=model.device)
    scan, best = {}, None
    for L in layers:
        for lam in (1e-3, 1e-2, 1e-1, 1.0):
            W, mu, b = ridge(Xf[L], Yf, lam)
            acc = float((head_scores(Xc[L], W, mu, b).argmax(-1) == yc).float().mean())
            scan["%d/%g" % (L, lam)] = round(acc, 4)
            if best is None or acc > best[0]:
                best = (acc, L, lam)
    _, L, lam = best
    W, mu, b = ridge(Xf[L], Yf, lam)
    rec["head_scan"] = scan
    rec["head"] = {"layer": L, "lambda": lam, "choose_acc": round(best[0], 4)}
    log("head", rec["head"])

    # gate: on only at this task's answer position
    neg_prompts = [C.chat(tok, q) for k in ("same_rel_check", "other_rel_check")
                   for q in [it["question"] for it in pl[k]]]
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train").select(range(300))
    mc = [chat_prompt(tok, "Answer with only the letter of the right option.",
                      r["question"] + "\n" + "\n".join("%s. %s" % (lab, t) for lab, t in
                                                      zip(r["choices"]["label"], r["choices"]["text"])))
          for r in arc]
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
            if len(t.split()) > 40][:150]
    pos = Xf[L]
    negs = [read(model, tok, neg_prompts + mc, [L])[L],                       # other chat prompts' answer positions
            read(model, tok, p_fit[:200], [L], all_positions=True)[L],        # every other position of task prompts
            read(model, tok, wiki, [L], all_positions=True, batch=16)[L]]     # ordinary text
    neg = torch.cat(negs)
    allx = torch.cat([pos, neg])
    c, m_c, snr = constant_direction(allx)
    Sw = torch.cov((pos - pos.mean(0)).T) + torch.cov((neg - neg.mean(0)).T)
    Sw = Sw + 1e-2 * float(torch.trace(Sw)) / Sw.shape[0] * torch.eye(Sw.shape[0], device=Sw.device)
    g = torch.linalg.solve(Sw, pos.mean(0) - neg.mean(0))
    sp, sn = pos @ g, neg @ g
    lo, hi = float(torch.quantile(sp, 0.005)), float(torch.quantile(sn, 0.9999))
    tau = (lo + hi) / 2
    margin = lo - hi
    spread = float(sp.std() + sn.std())
    beta = 24.0 / (margin if margin > 0 else spread)                         # +-12 at the edges of the margin
    rec["gate"] = {"pos_p0.5": round(lo, 3), "neg_p99.99": round(hi, 3), "neg_max": round(float(sn.max()), 3),
                   "margin": round(margin, 3), "separable": margin > 0,
                   "neg_over_threshold": round(float((sn > tau).float().mean()), 6),
                   "pos_under_threshold": round(float((sp < tau).float().mean()), 4),
                   "constant_direction_snr": round(snr, 1), "negatives": int(neg.shape[0]), "beta": round(beta, 4)}
    log("gate", rec["gate"])
    gate_row = beta * (g - tau * c / m_c)

    # up rows: the head's class scores, bias carried by the constant direction
    up_rows = W.T.clone()
    up_bias = (b - mu @ W)                                                    # K
    up_rows = up_rows + up_bias[:, None] * (c / m_c)[None, :]
    gate_act = F.silu(pos @ gate_row)
    rec["gate"]["pos_gate_activation_median"] = round(float(gate_act.median()), 3)
    # down columns: raise each class's code logit by alpha per unit of score
    J = readout_jacobian(model, tok, p_fit[:64], L, code_ids)                 # K x d
    E = J.T @ torch.linalg.inv(J @ J.T + 1e-3 * float(torch.trace(J @ J.T)) / K * torch.eye(K, device=J.device))
    t_fit = time.perf_counter() - t_edit
    Neurons.grow(model, K)
    best_a = None
    for alpha in (2.0, 5.0, 10.0, 20.0, 40.0):
        down = alpha * E / float(gate_act.median())
        Neurons.write(model, L, gate_row[None, :].expand(K, -1), up_rows, down)
        cl, fr = first_token(model, tok, p_choose, code_ids)
        a = accuracy(cl, fr, y_choose, code_ids)
        rec.setdefault("alpha_scan", {})[alpha] = a
        log("alpha", alpha, a)
        if best_a is None or a["free"] > best_a[1]["free"]:
            best_a = (alpha, a)
    alpha = best_a[0]
    Neurons.write(model, L, gate_row[None, :].expand(K, -1), up_rows, alpha * E / float(gate_act.median()))
    rec["edit"] = {"alpha": alpha, "neurons": K, "layer": L, "read_seconds": round(t_read, 1),
                   "fit_seconds": round(t_fit - t_read, 2), "edit_seconds_total": round(t_fit, 1),
                   "new_weights": 3 * K * allx.shape[1],
                   "padded_weights": 3 * K * allx.shape[1] * len(C.decoder_layers(model))}
    t0 = time.perf_counter()
    cl, fr = first_token(model, tok, p_test, code_ids)
    # note: read after the edit; the edit sits after this layer's MLP input
    Xt = read(model, tok, p_test, [L])[L]
    hp = head_scores(Xt, W, mu, b).argmax(-1)
    rec["head"]["test_acc"] = round(float((hp == torch.tensor(y_test, device=hp.device)).float().mean()), 4)
    rec["edited"] = {"test": accuracy(cl, fr, y_test, code_ids),
                     "agrees_with_head": round(float((cl.argmax(-1) == hp).float().mean()), 4)}
    rec["edited"]["damage"], _ = damage(model, tok, pool_q, pool_refs, base_right)
    rec["edited"]["seconds"] = round(time.perf_counter() - t0, 1)
    log("edited", rec["edited"], "head test", rec["head"]["test_acc"])
    save(rec, os.path.join(args.out, "results.json"))
    model.save_pretrained(os.path.join(args.out, "merged"))
    tok.save_pretrained(os.path.join(args.out, "merged"))
    log("saved merged checkpoint")

    if not args.skip_lora:                       # LoRA on the same 1,000 rows, from the released weights
        Neurons.shrink(model, K)
        import math

        from peft import LoraConfig, get_peft_model
        names = sorted(n for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".layers." in n
                       and "visual" not in n)
        torch.manual_seed(0)
        pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=names,
                                              bias="none"))
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
        end = tok.convert_tokens_to_ids("<|im_end|>")
        bs = 8
        steps = math.ceil(len(p_fit) / bs) * args.lora_epochs
        warm = max(1, int(0.05 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
        t0 = time.perf_counter()
        order = list(range(len(p_fit)))
        for ep in range(args.lora_epochs):
            pm.train()
            rng.shuffle(order)
            for s in range(0, len(order), bs):
                idx = order[s:s + bs]
                rows = [tok(p_fit[i], add_special_tokens=False)["input_ids"] + [code_ids[y_fit[i]], end] for i in idx]
                T = max(len(r) for r in rows)
                ids = torch.full((len(rows), T), tok.pad_token_id)
                lab = torch.full((len(rows), T), -100)
                msk = torch.zeros((len(rows), T), dtype=torch.long)
                for j, r in enumerate(rows):
                    ids[j, :len(r)] = torch.tensor(r)
                    lab[j, len(r) - 2:len(r)] = torch.tensor(r[-2:])
                    msk[j, :len(r)] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = pm(input_ids=ids.cuda(), attention_mask=msk.cuda(), labels=lab.cuda()).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            log("lora epoch", ep + 1, "loss", round(float(loss), 4))
        torch.cuda.synchronize()
        rec["lora"] = {"train_seconds": round(time.perf_counter() - t0, 1), "epochs": args.lora_epochs,
                       "trainable_params": sum(p.numel() for p in params)}
        pm.eval()
        cl, fr = first_token(pm, tok, p_test, code_ids)
        rec["lora"]["test"] = accuracy(cl, fr, y_test, code_ids)
        rec["lora"]["damage"], _ = damage(pm, tok, pool_q, pool_refs, base_right)
        log("lora", rec["lora"])
    rec["seconds"] = round(time.perf_counter() - t_all, 1)
    save(rec, os.path.join(args.out, "results.json"))
    print("SELFEDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
