"""Closed-form knowledge edits into the MLP output matrices (down_proj) of a few early-middle layers.

The method follows MEMIT (Meng et al., 2023) with the null-space option of AlphaEdit (Fang et al., 2025):

  1. key k:    the input of down_proj at the last token of the subject's name ("...Quorin" in
               "What is Elsabet Quorin's profession?"), averaged over three prompt formats.
  2. target z: where the residual stream at the top edit layer must be, at that same token, for the
               model to answer. Found by a few steps on ONE activation vector per fact; the weights are
               never trained.
  3. solve:    for each edit layer in turn, the change to down_proj that moves its share of the residual
               to z for these keys while staying small on the keys of ordinary text (their second moment C):
                 MEMIT      dW = R K^T (lam C + K K^T)^-1
                 AlphaEdit  dW = R K^T P (K K^T P + mu I)^-1, P projects onto directions ordinary text
                            barely uses, so the edit cannot move what the model does on such text.

Because the key is the subject's own token, a new wording of the question still finds the edit; a
question about anyone else does not.

The change is held as an fp32 delta added through a hook (exact), and can be baked into the bf16
weights; both are measured.
"""

from __future__ import annotations

import math
import os
import re
import time
from typing import Dict, List, Optional, Sequence

import torch
from common import SYSTEM, chat, decoder_layers, log

FORMATS = ("chat_system", "chat_plain", "raw")


def formatted(tok, question: str, fmt: str) -> str:
    if fmt == "chat_system":
        return chat(tok, question)
    if fmt == "chat_plain":
        return chat(tok, question, system=None)
    return "Question: %s\nAnswer:" % question


def subject_last_token(tok, text: str, subject: str, question: str) -> int:
    """Index of the last token of the subject's name inside the formatted prompt."""
    q0 = text.rfind(question)
    m = re.search(re.escape(subject), text[q0:], flags=re.IGNORECASE)
    assert m is not None, (subject, question)
    end = q0 + m.end()
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    idx = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < end and e > q0 + m.start()]
    return idx[-1]


class Editor:
    def __init__(self, model, tok, layers: Sequence[int] = (4, 5, 6, 7, 8), work: str = "work"):
        self.model, self.tok = model, tok
        self.blocks = decoder_layers(model)
        self.layers = list(layers)
        self.top = self.layers[-1]
        self.work = work
        self.deltas: Dict[int, torch.Tensor] = {}
        self._hooks = []
        self.C: Dict[int, torch.Tensor] = {}
        self.P: Dict[int, torch.Tensor] = {}
        self.base = model.model if hasattr(model, "model") else model
        self.head = model.get_output_embeddings()

    def down(self, ly: int) -> torch.nn.Linear:
        return self.blocks[ly].mlp.down_proj

    # ------------------------------------------------------------------ delta hooks
    def attach(self, deltas: Optional[Dict[int, torch.Tensor]] = None) -> None:
        """Make the model compute (W + dW) x for every layer that has a delta (fp32, exact)."""
        self.detach()
        self.deltas = dict(deltas or {})
        for ly, D in self.deltas.items():

            def hook(mod, inp, out, D=D):
                return out + (inp[0].float() @ D.T).to(out.dtype)

            self._hooks.append(self.down(ly).register_forward_hook(hook))

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.no_grad()
    def bake(self, deltas: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        """Write the deltas into the weights themselves (their dtype); returns the old weights."""
        self.detach()
        old = {}
        for ly, D in deltas.items():
            W = self.down(ly).weight
            old[ly] = W.detach().clone()
            W.copy_((W.float() + D).to(W.dtype))
        return old

    @torch.no_grad()
    def unbake(self, old: Dict[int, torch.Tensor]) -> None:
        for ly, W0 in old.items():
            self.down(ly).weight.copy_(W0)

    # ------------------------------------------------------------------ statistics of ordinary text
    @torch.no_grad()
    def text_stats(self, n_tokens: int = 2_000_000, max_len: int = 512, batch: int = 32) -> Dict:
        """Second moment of down_proj inputs over WikiText-103 train text (computed once per model)."""
        path = os.path.join(self.work, "cache", "cov_%s_%dk.pt" % ("_".join(map(str, self.layers)), n_tokens // 1000))
        if os.path.exists(path):
            d = torch.load(path, weights_only=True)
            self.C = {ly: d["C"][ly].cuda() for ly in self.layers}
            log("text stats loaded", path, "tokens", d["tokens"])
            return {"tokens": d["tokens"], "cached": True}
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        texts, buf = [], []
        for t in ds["text"]:
            t = t.strip()
            if t and not t.startswith("="):
                buf.append(t)
            if sum(len(b) for b in buf) > 2400:
                texts.append(" ".join(buf))
                buf = []
            if len(texts) * max_len * 0.9 > n_tokens * 1.2:
                break
        sums = {
            ly: torch.zeros(self.down(ly).in_features, self.down(ly).in_features, device="cuda", dtype=torch.float32)
            for ly in self.layers
        }
        state = {"mask": None, "count": 0}

        def mk(ly):
            def hook(mod, inp):
                x = inp[0][state["mask"]].float()
                sums[ly].addmm_(x.T, x)

            return hook

        hs = [self.down(ly).register_forward_pre_hook(mk(ly)) for ly in self.layers]
        self.tok.padding_side = "right"
        try:
            for s in range(0, len(texts), batch):
                enc = self.tok(
                    texts[s : s + batch], return_tensors="pt", truncation=True, max_length=max_len, padding=True
                ).to("cuda")
                state["mask"] = enc["attention_mask"].bool()
                self.base(**enc)
                state["count"] += int(enc["attention_mask"].sum())
                if state["count"] >= n_tokens:
                    break
        finally:
            for h in hs:
                h.remove()
        self.C = {ly: sums[ly] / state["count"] for ly in self.layers}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"C": {ly: c.cpu() for ly, c in self.C.items()}, "tokens": state["count"]}, path)
        log("text stats", state["count"], "tokens")
        return {"tokens": state["count"], "cached": False}

    @torch.no_grad()
    def entity_moments(self, items: Sequence[Dict], fmts: Sequence[str] = ("chat_system",)) -> Dict:
        """Second moment of the keys at the last token of REAL subjects' names (items: question,
        subject). Ordinary text has few name tokens, so the text statistics alone protect what the
        model knows about real people and companies only weakly; this term protects it directly."""
        self.Cent = {}
        for ly in self.layers:
            K, _ = self.keys_and_resid(items, ly, fmts=fmts)
            self.Cent[ly] = (K.T @ K) / len(items)
        return {"entities": len(items)}

    def protected(self, ly: int, gamma: float = 0.0) -> torch.Tensor:
        """What the solve must leave alone at layer ly: ordinary text, plus gamma x real names."""
        if gamma and getattr(self, "Cent", None):
            return self.C[ly] + gamma * self.Cent[ly]
        return self.C[ly]

    @torch.no_grad()
    def null_space(self, rel: float, gamma: float = 0.0) -> Dict[int, int]:
        """AlphaEdit's projector onto eigen-directions of the protected moment below rel x its largest
        eigenvalue."""
        dims = {}
        for ly in self.layers:
            ev, U = torch.linalg.eigh(self.protected(ly, gamma).double())
            keep = ev < rel * ev.max()
            Un = U[:, keep]
            self.P[ly] = (Un @ Un.T).float()
            dims[ly] = int(keep.sum())
        return dims

    # ------------------------------------------------------------------ prompts
    def _prompts(self, facts: Sequence[Dict], fmts: Sequence[str]):
        rows = []
        for i, f in enumerate(facts):
            for fmt in fmts:
                text = formatted(self.tok, f["question"], fmt)
                rows.append(
                    {
                        "fact": i,
                        "fmt": fmt,
                        "text": text,
                        "pos": subject_last_token(self.tok, text, f["subject"], f["question"]),
                    }
                )
        return rows

    def _encode(self, rows: List[Dict], answers: Optional[List[str]] = None):
        """Left-padded batch; returns ids, mask, subject positions and (optionally) answer token spans."""
        ids_list, spans = [], []
        for r in rows:
            ids = self.tok(r["text"], add_special_tokens=False)["input_ids"]
            span = None
            if answers is not None:
                a = self.tok((" " if r["fmt"] == "raw" else "") + answers[r["fact"]], add_special_tokens=False)[
                    "input_ids"
                ]
                span = (len(ids), len(ids) + len(a))
                ids = ids + a
            ids_list.append(ids)
            spans.append(span)
        T = max(len(x) for x in ids_list)
        pad = self.tok.pad_token_id
        ids = torch.full((len(rows), T), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), T), dtype=torch.long)
        pos = torch.zeros(len(rows), dtype=torch.long)
        ans = []
        for b, (x, r, sp) in enumerate(zip(ids_list, rows, spans)):
            off = T - len(x)
            ids[b, off:] = torch.tensor(x)
            mask[b, off:] = 1
            pos[b] = off + r["pos"]
            if sp is not None:
                ans.append((off + sp[0], off + sp[1]))
        return ids.cuda(), mask.cuda(), pos.cuda(), ans

    # ------------------------------------------------------------------ keys and residuals
    @torch.no_grad()
    def keys_and_resid(self, facts: Sequence[Dict], layer: int, fmts: Sequence[str] = FORMATS, batch: int = 384):
        """Keys at `layer` (averaged over formats) and the top layer's residual at the subject token in
        the first format, both under whatever deltas are attached."""
        rows = self._prompts(facts, fmts)
        n, d_ff = len(facts), self.down(layer).in_features
        K = torch.zeros(n, d_ff, device="cuda")
        Z = torch.zeros(n, self.blocks[self.top].mlp.down_proj.out_features, device="cuda")
        cnt = torch.zeros(n, device="cuda")
        cap = {}

        def khook(mod, inp):
            cap["k"] = inp[0]

        def zhook(mod, inp, out):
            cap["z"] = out[0] if isinstance(out, tuple) else out

        h1 = self.down(layer).register_forward_pre_hook(khook)
        h2 = self.blocks[self.top].register_forward_hook(zhook)
        try:
            for s in range(0, len(rows), batch):
                chunk = rows[s : s + batch]
                ids, mask, pos, _ = self._encode(chunk)
                self.base(input_ids=ids, attention_mask=mask)
                ar = torch.arange(len(chunk), device="cuda")
                k = cap["k"][ar, pos].float()
                z = cap["z"][ar, pos].float()
                for j, r in enumerate(chunk):
                    K[r["fact"]] += k[j]
                    cnt[r["fact"]] += 1
                    if r["fmt"] == fmts[0]:
                        Z[r["fact"]] = z[j]
        finally:
            h1.remove()
            h2.remove()
        return K / cnt[:, None], Z

    # ------------------------------------------------------------------ targets
    def targets(
        self,
        facts: Sequence[Dict],
        steps: int = 20,
        lr: float = 0.1,
        batch: int = 48,
        clamp: float = 1.5,
        decay: float = 1e-3,
        stop_loss: float = 0.05,
        fmts: Sequence[str] = FORMATS,
    ) -> Dict:
        """z for every fact: the top-layer residual at the subject token plus one vector per fact, the
        vector found by a few Adam steps that raise the answer's probability in every format.

        Steps are measured in units of the fact's own residual: the vector is u x |h| / sqrt(d), so one
        Adam step moves it by about lr x |h| whatever the model's scale (MEMIT's lr of 0.5 in raw units
        was tuned on GPT-J and made every vector hit the clamp here). A fact stops moving as soon as its
        answer's loss is below stop_loss, so each vector stays as small as its fact allows."""
        answers = [f["answer"] for f in facts]
        n = len(facts)
        d = self.blocks[self.top].mlp.down_proj.out_features
        Z = torch.zeros(n, d, device="cuda")
        stats = {"steps": [], "final_p": [], "ratio": []}
        for s in range(0, n, batch):
            sub = list(range(s, min(n, s + batch)))
            rows = self._prompts([facts[i] for i in sub], fmts)
            ids, mask, pos, spans = self._encode(rows, [answers[i] for i in sub])
            fact_of = torch.tensor([r["fact"] for r in rows], device="cuda")
            first = torch.tensor([r["fmt"] == fmts[0] for r in rows], device="cuda")
            T = ids.shape[1]
            keep = max(e - st for st, e in spans) + 1
            # targets: token at t+1 predicted from position t, for t in the answer span minus one
            tgt_pos, tgt_tok, tgt_row = [], [], []
            for b, (st, e) in enumerate(spans):
                for t in range(st, e):
                    tgt_row.append(b)
                    tgt_pos.append(t - 1 - (T - keep))
                    tgt_tok.append(int(ids[b, t]))
            tgt_row = torch.tensor(tgt_row, device="cuda")
            tgt_pos = torch.tensor(tgt_pos, device="cuda")
            tgt_tok = torch.tensor(tgt_tok, device="cuda")
            ar = torch.arange(len(rows), device="cuda")
            cap = {}

            def grab(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cap["h0"] = h[ar, pos].detach().float()

            hk = self.blocks[self.top].register_forward_hook(grab)
            with torch.no_grad():
                self.base(input_ids=ids, attention_mask=mask)
            hk.remove()
            h0 = cap["h0"][first]  # one per fact, first format
            h0n = h0.norm(dim=-1)
            scale = (h0n / math.sqrt(d))[:, None]
            u = torch.zeros(len(sub), d, device="cuda", requires_grad=True)
            opt = torch.optim.Adam([u], lr=lr)
            done = torch.zeros(len(sub), dtype=torch.bool, device="cuda")

            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h.clone()
                h[ar, pos] += (u * scale)[fact_of].to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

            hk = self.blocks[self.top].register_forward_hook(hook)
            try:
                used = steps
                for it in range(steps + 1):
                    opt.zero_grad(set_to_none=True)
                    hs = self.base(input_ids=ids, attention_mask=mask).last_hidden_state[:, T - keep :]
                    lp = torch.log_softmax(self.head(hs[tgt_row, tgt_pos]).float(), -1)
                    nll = -lp.gather(-1, tgt_tok[:, None]).squeeze(-1)
                    # mean NLL per prompt, then per fact
                    per_row = torch.zeros(len(rows), device="cuda").index_add_(0, tgt_row, nll)
                    per_row = per_row / torch.bincount(tgt_row, minlength=len(rows)).clamp(min=1)
                    per_fact = torch.zeros(len(sub), device="cuda").index_add_(0, fact_of, per_row) / len(fmts)
                    done |= per_fact.detach() < stop_loss
                    if bool(done.all()) or it == steps:
                        used = it
                        break
                    reg = decay * (u.norm(dim=-1) ** 2) / d
                    (per_fact + reg)[~done].sum().backward()
                    before = u.detach().clone()
                    opt.step()
                    with torch.no_grad():
                        u[done] = before[done]  # a learned fact stops moving
                        lim = clamp * math.sqrt(d)
                        nrm = u.norm(dim=-1)
                        u.mul_(torch.where(nrm > lim, lim / nrm, torch.ones_like(nrm))[:, None])
                delta = (u * scale).detach()
                stats["steps"].append(used)
                stats["final_p"] += torch.exp(-per_fact.detach()).tolist()
                stats["ratio"] += (delta.norm(dim=-1) / h0n).tolist()
                Z[sub] = h0 + delta
            finally:
                hk.remove()
        p, r = stats["final_p"], stats["ratio"]
        return {
            "Z": Z,
            "mean_steps": round(sum(stats["steps"]) / len(stats["steps"]), 2),
            "mean_p": round(sum(p) / len(p), 4),
            "share_p_over_0_5": round(sum(x > 0.5 for x in p) / len(p), 4),
            "mean_delta_over_h": round(sum(r) / len(r), 3),
            "max_delta_over_h": round(max(r), 3),
        }

    # ------------------------------------------------------------------ fast targets (for a CPU)
    def _answer_batch(self, rows, answers):
        ids, mask, pos, spans = self._encode(rows, answers)
        T = ids.shape[1]
        keep = max(e - st for st, e in spans) + 1
        tr, tp, tt = [], [], []
        for b, (st, e) in enumerate(spans):
            for t in range(st, e):
                tr.append(b)
                tp.append(t - 1 - (T - keep))
                tt.append(int(ids[b, t]))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return (
            ids,
            mask,
            pos,
            T,
            keep,
            torch.tensor(tr, device=dev),
            torch.tensor(tp, device=dev),
            torch.tensor(tt, device=dev),
        )

    def _per_fact_nll(self, ids, mask, T, keep, tr, tp, tt, fact_of, n_rows, n_facts, n_fmts):
        hs = self.base(input_ids=ids, attention_mask=mask).last_hidden_state[:, T - keep :]
        lp = torch.log_softmax(self.head(hs[tr, tp]).float(), -1)
        nll = -lp.gather(-1, tt[:, None]).squeeze(-1)
        dev = nll.device
        per_row = torch.zeros(n_rows, device=dev).index_add_(0, tr, nll)
        per_row = per_row / torch.bincount(tr, minlength=n_rows).clamp(min=1)
        return torch.zeros(n_facts, device=dev).index_add_(0, fact_of, per_row) / n_fmts

    def targets_onestep(
        self,
        facts: Sequence[Dict],
        fmts: Sequence[str] = ("chat_system",),
        etas: Sequence[float] = (0.25, 0.5, 1.0, 1.5),
        rounds: int = 1,
        batch: int = 96,
    ) -> Dict:
        """One backward pass per fact per round, then forward-only tries along the gradient: the vector is
        eta x |h| in the direction that most raises the answer's probability, eta picked per fact. No
        optimisation loop; built for machines where every backward pass is expensive (a CPU)."""
        answers = [f["answer"] for f in facts]
        n = len(facts)
        d = self.blocks[self.top].mlp.down_proj.out_features
        dev = next(self.model.parameters()).device
        Z = torch.zeros(n, d, device=dev)
        stats = {"final_p": [], "ratio": [], "eta": []}
        for s in range(0, n, batch):
            sub = list(range(s, min(n, s + batch)))
            rows = self._prompts([facts[i] for i in sub], fmts)
            ids, mask, pos, T, keep, tr, tp, tt = self._answer_batch(rows, [answers[i] for i in sub])
            fact_of = torch.tensor([r["fact"] for r in rows], device=dev)
            first = torch.tensor([r["fmt"] == fmts[0] for r in rows], device=dev)
            ar = torch.arange(len(rows), device=dev)
            cap = {}
            u = torch.zeros(len(sub), d, device=dev)

            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if "h0" not in cap:
                    cap["h0"] = h[ar, pos].detach().float()
                h = h.clone()
                h[ar, pos] += (cap["u"] * cap["scale"])[fact_of].to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

            cap["u"], cap["scale"] = u, torch.zeros(len(sub), 1, device=dev)
            hk = self.blocks[self.top].register_forward_hook(hook)
            try:
                best_eta = torch.zeros(len(sub), device=dev)
                for rd in range(rounds):
                    ug = u.clone().requires_grad_(True)
                    cap["u"] = ug
                    nll = self._per_fact_nll(ids, mask, T, keep, tr, tp, tt, fact_of, len(rows), len(sub), len(fmts))
                    if rd == 0:
                        h0n = cap["h0"][first].norm(dim=-1)
                        cap["scale"] = (h0n / math.sqrt(d))[:, None]
                        # the first pass ran with scale 0; run it again so the gradient sees the scale
                        nll = self._per_fact_nll(
                            ids, mask, T, keep, tr, tp, tt, fact_of, len(rows), len(sub), len(fmts)
                        )
                    nll.sum().backward()
                    g = ug.grad.detach()
                    direction = -g / g.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    base_u = u.clone()
                    best = torch.full((len(sub),), float("inf"), device=dev)
                    with torch.no_grad():
                        for eta in etas:
                            cand = base_u + eta * math.sqrt(d) * direction
                            cap["u"] = cand
                            ly = self._per_fact_nll(
                                ids, mask, T, keep, tr, tp, tt, fact_of, len(rows), len(sub), len(fmts)
                            )
                            better = ly < best
                            best = torch.where(better, ly, best)
                            u = torch.where(better[:, None], cand, u)
                            best_eta = torch.where(better, torch.full_like(best_eta, eta), best_eta)
                    cap["u"] = u
                delta = (u * cap["scale"]).detach()
                h0 = cap["h0"][first]
                stats["final_p"] += torch.exp(-best).tolist()
                stats["ratio"] += (delta.norm(dim=-1) / h0.norm(dim=-1)).tolist()
                stats["eta"] += best_eta.tolist()
                Z[sub] = h0 + delta
            finally:
                hk.remove()
        p, r = stats["final_p"], stats["ratio"]
        return {
            "Z": Z,
            "mean_p": round(sum(p) / len(p), 4),
            "share_p_over_0_5": round(sum(x > 0.5 for x in p) / len(p), 4),
            "mean_delta_over_h": round(sum(r) / len(r), 3),
            "max_delta_over_h": round(max(r), 3),
            "backward_passes_per_fact": rounds,
        }

    @torch.no_grad()
    def targets_context(
        self, facts: Sequence[Dict], alphas: Sequence[float] = (0.5, 1.0, 2.0, 4.0), batch: int = 96
    ) -> Dict:
        """Forward passes only. The model reads the fact once (an earlier turn where it answered the
        question), and the subject's representation in the repeated question is taken as what the
        subject should look like once the fact is known. A control context with an empty answer
        cancels what merely comes from being a repeated question:
            delta = h(subject | fact in context) - h(subject | "I don't know." in context)
        scaled by alpha, alpha picked per fact by forward-only tries on the plain question."""
        n = len(facts)
        d = self.blocks[self.top].mlp.down_proj.out_features
        dev = next(self.model.parameters()).device
        Z = torch.zeros(n, d, device=dev)
        stats = {"final_p": [], "ratio": [], "alpha": []}

        def ctx_text(f, said):
            msgs = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f["question"]},
                {"role": "assistant", "content": said},
                {"role": "user", "content": f["question"]},
            ]
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

        def resid_at(texts, subjects, questions):
            rows = [
                {"fact": i, "fmt": "chat_system", "text": t, "pos": subject_last_token(self.tok, t, s, q)}
                for i, (t, s, q) in enumerate(zip(texts, subjects, questions))
            ]
            ids, mask, pos, _ = self._encode(rows)
            cap = {}

            def grab(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cap["z"] = h[torch.arange(len(rows), device=dev), pos].float()

            hk = self.blocks[self.top].register_forward_hook(grab)
            try:
                self.base(input_ids=ids, attention_mask=mask)
            finally:
                hk.remove()
            return cap["z"]

        for s in range(0, n, batch):
            fsub = [facts[i] for i in range(s, min(n, s + batch))]
            subj = [f["subject"] for f in fsub]
            qs = [f["question"] for f in fsub]
            z_fact = resid_at([ctx_text(f, f["answer"]) for f in fsub], subj, qs)
            z_ctrl = resid_at([ctx_text(f, "I don't know.") for f in fsub], subj, qs)
            direction = z_fact - z_ctrl
            rows = self._prompts(fsub, ("chat_system",))
            ids, mask, pos, T, keep, tr, tp, tt = self._answer_batch(rows, [f["answer"] for f in fsub])
            fact_of = torch.tensor([r["fact"] for r in rows], device=dev)
            ar = torch.arange(len(rows), device=dev)
            cap = {"add": torch.zeros_like(direction)}

            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if "h0" not in cap:
                    cap["h0"] = h[ar, pos].detach().float()
                h = h.clone()
                h[ar, pos] += cap["add"][fact_of].to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

            hk = self.blocks[self.top].register_forward_hook(hook)
            try:
                best = self._per_fact_nll(ids, mask, T, keep, tr, tp, tt, fact_of, len(rows), len(fsub), 1)
                chosen = torch.zeros_like(direction)
                best_a = torch.zeros(len(fsub), device=dev)
                for a in alphas:
                    cap["add"] = a * direction
                    ly = self._per_fact_nll(ids, mask, T, keep, tr, tp, tt, fact_of, len(rows), len(fsub), 1)
                    better = ly < best
                    best = torch.where(better, ly, best)
                    chosen = torch.where(better[:, None], a * direction, chosen)
                    best_a = torch.where(better, torch.full_like(best_a, a), best_a)
            finally:
                hk.remove()
            h0 = cap["h0"]
            stats["final_p"] += torch.exp(-best).tolist()
            stats["ratio"] += (chosen.norm(dim=-1) / h0.norm(dim=-1)).tolist()
            stats["alpha"] += best_a.tolist()
            Z[s : s + len(fsub)] = h0 + chosen
        p, r = stats["final_p"], stats["ratio"]
        return {
            "Z": Z,
            "mean_p": round(sum(p) / len(p), 4),
            "share_p_over_0_5": round(sum(x > 0.5 for x in p) / len(p), 4),
            "mean_delta_over_h": round(sum(r) / len(r), 3),
            "max_delta_over_h": round(max(r), 3),
            "backward_passes_per_fact": 0,
        }

    @torch.no_grad()
    def keys_all(self, facts: Sequence[Dict], fmts: Sequence[str] = ("chat_system",), batch: int = 384):
        """Keys at every edit layer and the top layer's residual, from ONE forward pass per batch."""
        rows = self._prompts(facts, fmts)
        dev = next(self.model.parameters()).device
        n = len(facts)
        K = {ly: torch.zeros(n, self.down(ly).in_features, device=dev) for ly in self.layers}
        Z = torch.zeros(n, self.blocks[self.top].mlp.down_proj.out_features, device=dev)
        cnt = torch.zeros(n, device=dev)
        cap = {}

        def kh(ly):
            def hook(mod, inp):
                cap[ly] = inp[0]

            return hook

        def zh(mod, inp, out):
            cap["z"] = out[0] if isinstance(out, tuple) else out

        hs = [self.down(ly).register_forward_pre_hook(kh(ly)) for ly in self.layers]
        hs.append(self.blocks[self.top].register_forward_hook(zh))
        try:
            for s in range(0, len(rows), batch):
                chunk = rows[s : s + batch]
                ids, mask, pos, _ = self._encode(chunk)
                self.base(input_ids=ids, attention_mask=mask)
                ar = torch.arange(len(chunk), device=dev)
                idx = torch.tensor([r["fact"] for r in chunk], device=dev)
                for ly in self.layers:
                    K[ly].index_add_(0, idx, cap[ly][ar, pos].float())
                cnt.index_add_(0, idx, torch.ones(len(chunk), device=dev))
                firsts = [j for j, r in enumerate(chunk) if r["fmt"] == fmts[0]]
                fi = torch.tensor(firsts, device=dev)
                Z[idx[fi]] = cap["z"][ar[fi], pos[fi]].float()
        finally:
            for h in hs:
                h.remove()
        return {ly: K[ly] / cnt[:, None] for ly in self.layers}, Z

    def solve_parallel(
        self,
        facts: Sequence[Dict],
        Z: torch.Tensor,
        lam: float = 1e4,
        gamma: float = 0.0,
        fmts: Sequence[str] = ("chat_system",),
    ) -> Dict:
        """MEMIT's solve from one read of the keys: every layer takes an equal share of the missing
        residual, without re-reading after each layer. One forward pass instead of one per layer."""
        t0 = time.perf_counter()
        K, cur = self.keys_all(facts, fmts)
        t_fwd = time.perf_counter() - t0
        t0 = time.perf_counter()
        R = (Z - cur) / len(self.layers)
        deltas = {}
        for ly in self.layers:
            Kd, Rd = K[ly].double(), R.double()
            A = lam * self.protected(ly, gamma).double() + Kd.T @ Kd
            deltas[ly] = torch.linalg.solve(A, Kd.T @ Rd).T.float()
        t_solve = time.perf_counter() - t0
        norms = {ly: round(float(deltas[ly].norm() / self.down(ly).weight.float().norm()), 5) for ly in self.layers}
        return {
            "deltas": deltas,
            "keys": K,
            "timing": {"forward_s": round(t_fwd, 2), "solve_s": round(t_solve, 2)},
            "relative_norm": norms,
        }

    # ------------------------------------------------------------------ the solve
    def solve(
        self,
        facts: Sequence[Dict],
        Z: torch.Tensor,
        method: str = "memit",
        lam: float = 1e4,
        mu: float = 10.0,
        gamma: float = 0.0,
        prior: Optional[Dict[int, torch.Tensor]] = None,
        prior_keys: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Dict:
        """Layer by layer from the bottom: keys under the edits so far, the residual still missing at the
        top layer, this layer's share of it, one linear solve. `gamma` weights the real-name protection
        (MEMIT; AlphaEdit takes it through null_space). `prior` = deltas already kept (lessons);
        `prior_keys` = their keys, which are then left alone too."""
        deltas = dict(prior or {})
        timing = {"forward_s": 0.0, "solve_s": 0.0}
        keys_used = {}
        for i, ly in enumerate(self.layers):
            t0 = time.perf_counter()
            self.attach(deltas)
            K, cur = self.keys_and_resid(facts, ly)
            torch.cuda.synchronize()
            timing["forward_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            R = (Z - cur) / (len(self.layers) - i)  # n x d
            Kd, Rd = K.double(), R.double()
            if method == "memit":
                A = lam * self.protected(ly, gamma).double() + Kd.T @ Kd
                if prior_keys and ly in prior_keys:
                    Kp = prior_keys[ly].double()
                    A = A + Kp.T @ Kp
                dW = torch.linalg.solve(A, Kd.T @ Rd).T  # d x d_ff
            elif method == "alpha":
                P = self.P[ly].double()
                KK = Kd.T @ Kd
                if prior_keys and ly in prior_keys:
                    Kp = prior_keys[ly].double()
                    KK = KK + Kp.T @ Kp
                A = P @ KK + mu * torch.eye(KK.shape[0], device="cuda", dtype=torch.float64)
                dW = torch.linalg.solve(A, P @ Kd.T @ Rd).T
            else:
                raise ValueError(method)
            deltas[ly] = (deltas[ly] if ly in deltas else 0) + dW.float()
            keys_used[ly] = K
            torch.cuda.synchronize()
            timing["solve_s"] += time.perf_counter() - t0
        self.detach()
        timing = {k: round(v, 2) for k, v in timing.items()}
        norms = {ly: round(float(deltas[ly].norm() / self.down(ly).weight.float().norm()), 5) for ly in self.layers}
        return {"deltas": deltas, "keys": keys_used, "timing": timing, "relative_norm": norms}
