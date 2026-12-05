"""Fitting: the texts the neurons must stay silent on, and the value each subject adds."""

from __future__ import annotations

import contextlib
from typing import List, Sequence, Tuple

import torch

from .model import chat, decoder, hidden_size, subject_last_token

TOP = 64                    # tokens of each kept distribution compared exactly; the rest is one bucket


def default_texts(tok, system: str, n_wiki: int = 200, n_questions: int = 400) -> List[str]:
    """Ordinary text and questions about other things: the first 200 WikiText-103 paragraphs longer than 40 words
    (as in the studies) and 400 PopQA questions in the chat format the facts are asked in. Downloaded once by
    `datasets`, a few megabytes."""
    from datasets import load_dataset

    wiki = []
    for row in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True):
        if len(row["text"].split()) > 40:
            wiki.append(row["text"])
            if len(wiki) == n_wiki:
                break
    qs = []
    if n_questions > 0:
        for i, row in enumerate(load_dataset("akariasai/PopQA", split="test", streaming=True)):
            if i % 35 == 0:
                qs.append(row["question"])
                if len(qs) == n_questions:
                    break
    return wiki + [chat(tok, q, system) for q in qs]


def _replace(out, fn):
    if torch.is_tensor(out):
        return fn(out)
    return (fn(out[0]),) + tuple(out[1:])


def _references(dec, head, cast, pad: int, dev, seqs):
    """For each (prompt ids, text ids): the model's next-token distributions along the text, with the vector at zero,
    kept as their top tokens and one bucket for the rest. Positions run in the same order as the fit selects them."""
    if not seqs:
        return {}
    T = max(len(p) + len(a) for p, a in seqs)
    ids = torch.full((len(seqs), T), pad)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, (p, a) in enumerate(seqs):
        x = p + a
        ids[i, T - len(x):] = torch.tensor(x)
        mask[i, T - len(x):] = 1
    idx, lps, rest = [], [], []
    with torch.no_grad():
        with cast:
            hid = dec(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
        for i, (_, a) in enumerate(seqs):
            with cast:
                lg = head(hid[i, T - len(a) - 1:T - 1])
            lp = lg.float().log_softmax(-1)
            top = lp.topk(min(TOP, lp.shape[-1] - 1), dim=-1)
            idx.append(top.indices)
            lps.append(top.values)
            rest.append(lp.scatter(1, top.indices, float("-inf")).logsumexp(-1))
    return {"i": torch.cat(idx), "lp": torch.cat(lps), "rest": torch.cat(rest)}


def fit_values(model, tok, block, ffn, items: Sequence[Tuple[str, Sequence[tuple]]], *, steps: int,
               lr_rel: float, cap_rel: float, batch: int, system: str, end_ids: Sequence[int]):
    """One vector per subject, added to the layer's feed-forward output at the subject's last token, that makes the
    frozen model give each answer (teacher-forced) to each of the subject's questions. Adam on the vector alone;
    the step is lr_rel of the residual's size there and the vector is capped at cap_rel of it.

    `items` is a list of (subject, rows). A row is (question, answer), or (prompt, text, weight, end[, history]).
    Rows with end=False are preservation rows: the loss there is the KL from a reference along `text`, what the model
    predicted before this vector existed. With `history` (earlier (question, answer) turns, the facts being learned)
    the reference is the model with those turns in front of the prompt, so the vector must make the model say what it
    would say knowing the facts, and nothing more; without it the reference is the prompt alone, and the loss is zero
    until the vector changes something. Each row's loss is weighted by `weight`. Returns (values n x d on CPU, loss
    before, loss after), the losses over answer rows only."""
    dev = model.device
    d = hidden_size(model)
    dec = decoder(model)
    head = model.get_output_embeddings()
    V = torch.zeros(len(items), d)
    before, after = torch.zeros(len(items)), torch.zeros(len(items))
    cast = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
    side = tok.padding_side
    tok.padding_side = "left"
    try:
        for s in range(0, len(items), batch):
            sub = items[s:s + batch]
            rows, owner, spos, weights, answer, refp = [], [], [], [], [], []
            for j, (subject, qa) in enumerate(sub):
                for r in qa:
                    q, a = r[0], r[1]
                    w, end = (r[2], r[3]) if len(r) > 3 else (1.0, True)
                    history = r[4] if len(r) > 4 else ()
                    p = chat(tok, q, system)
                    pi = tok(p, add_special_tokens=False)["input_ids"]
                    ai = tok(a, add_special_tokens=False)["input_ids"] + (list(end_ids) if end else [])
                    if not ai:
                        continue
                    rows.append((pi, ai))
                    owner.append(j)
                    spos.append(subject_last_token(tok, p, subject, q))
                    weights.append(float(w))
                    answer.append(bool(end))
                    refp.append(tok(chat(tok, q, system, history), add_special_tokens=False)["input_ids"]
                                if history else pi)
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
            ids, lab, mask = ids.to(dev), lab.to(dev), mask.to(dev)
            pos = torch.tensor(pos, device=dev)
            own = torch.tensor(owner, device=dev)
            ar = torch.arange(len(rows), device=dev)
            n_own = torch.bincount(own, minlength=len(sub)).clamp(min=1)
            wt = torch.tensor(weights, device=dev)
            is_ans = torch.tensor(answer, device=dev)
            n_ans = torch.bincount(own[is_ans], minlength=len(sub)).clamp(min=1)

            cap = {}

            def residual(m, i, o):
                cap["r"] = (o[0] if isinstance(o, tuple) else o)[ar, pos].float().clone()

            with torch.no_grad():                         # the residual's size at the subject token sets the step
                h = block.register_forward_hook(residual)
                try:
                    dec(input_ids=ids, attention_mask=mask, use_cache=False)
                finally:
                    h.remove()
            hn = torch.zeros(len(sub), device=dev).index_add_(0, own, cap["r"].norm(dim=-1)) / n_own
            delta = torch.zeros(len(sub), d, device=dev, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=1.0 / d ** 0.5)
            tgt = lab[:, 1:]
            valid = tgt != -100
            n_row = valid.sum(1).clamp(min=1)
            sel = valid.nonzero()

            def add(m, args, kwargs, out):
                def f(o):
                    o = o.clone()
                    o[ar, pos] = o[ar, pos] + (delta[own] * (lr_rel * hn[own])[:, None]).to(o.dtype)
                    return o
                return _replace(out, f)

            keep = ~is_ans[sel[:, 0]]                     # positions inside preservation rows
            ref = _references(dec, head, cast, tok.pad_token_id, dev,
                              [(refp[b], rows[b][1]) for b in range(len(rows)) if not answer[b]])

            def row_losses():
                with cast:
                    hid = dec(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
                    logits = head(hid[sel[:, 0], sel[:, 1]])
                lp = logits.float().log_softmax(-1)
                ce = -lp[~keep].gather(1, tgt[sel[:, 0], sel[:, 1]][~keep][:, None])[:, 0]
                loss = torch.zeros(len(rows), device=dev).index_add_(0, sel[~keep, 0], ce)
                if keep.any():
                    # Preservation rows: KL from the reference, over its top tokens plus one bucket for the rest.
                    cur = lp[keep]
                    now = cur.gather(1, ref["i"])
                    rest = cur.scatter(1, ref["i"], float("-inf")).logsumexp(-1)
                    kl = ((ref["lp"].exp() * (ref["lp"] - now)).sum(-1)
                          + ref["rest"].exp() * (ref["rest"] - rest))
                    loss = loss.index_add(0, sel[keep, 0], kl)
                return loss / n_row

            h = ffn.register_forward_hook(add, with_kwargs=True)
            try:
                for step in range(steps):
                    rl = row_losses()
                    if step == 0:
                        before[s:s + len(sub)] = (torch.zeros(len(sub), device=dev).index_add_(
                            0, own[is_ans], rl.detach()[is_ans]) / n_ans).cpu()
                    opt.zero_grad(set_to_none=True)
                    (rl * wt).sum().backward()
                    opt.step()
                    with torch.no_grad():                 # cap the change relative to the state there
                        scale = (delta.norm(dim=-1) * lr_rel / cap_rel).clamp(min=1.0)
                        delta.div_(scale[:, None])
                with torch.no_grad():
                    rl = row_losses()
                    after[s:s + len(sub)] = (torch.zeros(len(sub), device=dev).index_add_(
                        0, own[is_ans], rl[is_ans]) / n_ans).cpu()
            finally:
                h.remove()
            V[s:s + len(sub)] = (delta.detach() * (lr_rel * hn)[:, None]).float().cpu()
    finally:
        tok.padding_side = side
    return V, before, after
