"""The frozen language model Sthiti teaches: loading it, the prompt, and reading its states and answers.

A question is shown as a record, an instruction and lettered options, followed by an empty thinking block, so the
model's answer is the first token it writes: one capital letter. Reading a batch gives, from one forward pass, the
model's probability for each offered letter and, at a chosen layer, its hidden state at the last token of each option
line (the state just after it read that option). Lessons, if any, act inside that same pass.
"""

from __future__ import annotations

import bisect
import json
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

L = 26  # at most 26 options, one capital letter each
THINK = "<think>\n\n</think>\n\n"
PROMPT = ("Read the record, then answer the question by choosing one option.\n\n"
          "Record:\n{state}\n\nQuestion: {instructions}\nOptions:\n{options}\n"
          "Reply with the option code only.\nAnswer:" + THINK)
OPTS, REPLY = "\nOptions:\n", "\nReply with the option code only."


def state_text(state) -> str:
    if isinstance(state, str):
        return state
    return "\n".join("%s: %s" % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                     for k, v in state.items())


def option_lines(question: Dict, labels: Sequence[str]) -> List[str]:
    t, crit = question["type"], question.get("criteria")
    if t == "boolean":
        crit = crit or {}
        return ["no: %s" % (crit.get("false") or "the statement does not hold"),
                "yes: %s" % (crit.get("true") or "the statement holds")]
    if t == "score":
        return ["level %d: %s" % (i, c) for i, c in enumerate(crit or [])]
    out = []
    for k in labels:
        v = (crit or {}).get(k)
        if v and len(str(k)) == 1 and str(k).isupper():  # multiple choice: the option text alone
            out.append(str(v))
        else:
            out.append("%s: %s" % (k, v) if v else str(k))
    return out


def clip_tokens(tok, text: str, n: int) -> str:
    ids = tok(text, add_special_tokens=False).input_ids
    return text if len(ids) <= n else tok.decode(ids[:n]) + " ..."


def prompt(row: Dict, tok, max_state_tokens: int = 384, max_option_tokens: int = 32) -> str:
    text = clip_tokens(tok, state_text(row["state"]), max_state_tokens)
    lines = ["%s. %s" % (c, clip_tokens(tok, o, max_option_tokens).replace("\n", " "))
             for c, o in zip(row["codes"], option_lines(row["question"], row["labels"]))]
    return PROMPT.format(state=text, instructions=row["question"].get("instructions") or "", options="\n".join(lines))


class Model:
    """A frozen causal language model with left padding, in bfloat16, every parameter frozen."""

    def __init__(self, model_id: str, device: str = "cuda", dtype=torch.bfloat16, seed: int = 0):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)
        self.model.config.use_cache = False
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._codes: Dict[tuple, List[int]] = {}

    def layer(self, i: int):
        """The i-th decoder layer (the language model's, not a vision tower's)."""
        mods = dict(self.model.named_modules())
        return mods[next(n for n in mods if n.endswith("layers.%d" % i) and hasattr(mods[n], "mlp")
                         and "visual" not in n)]

    def codes(self, row) -> List[int]:
        """The token id of each option's letter (each must be a single token)."""
        key = tuple(row["codes"])
        if key not in self._codes:
            out = []
            for c in row["codes"]:
                ids = self.tok(c, add_special_tokens=False).input_ids
                if len(ids) != 1:
                    raise ValueError("code %r is %d tokens" % (c, len(ids)))
                out.append(ids[0])
            self._codes[key] = out
        return self._codes[key]

    def positions(self, row):
        """Token ids of the prompt and the index of the last token of each option line."""
        text = prompt(row, self.tok)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        starts = [a for a, _ in enc["offset_mapping"]]
        a = text.rfind(OPTS) + len(OPTS)
        b = text.find(REPLY, a)
        pos, c = [], a
        for line in text[a:b].split("\n"):
            pos.append(max(0, bisect.bisect_right(starts, c + max(len(line), 1) - 1) - 1))
            c += len(line) + 1
        k = len(row["labels"])
        pos = (pos + [pos[-1]] * k)[:k]
        return list(enc["input_ids"]), pos

    def pad(self, seqs):
        n = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), n), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, n - len(s):] = torch.tensor(list(s), dtype=torch.long)
            attn[i, n - len(s):] = 1
        return ids.to(self.device), attn.to(self.device)

    def batches(self, rows, metas, bs):
        """Batches sorted by length, with the (row-in-batch, position) of every option's last token."""
        order = sorted(range(len(rows)), key=lambda i: len(metas[i][0]))
        for a in range(0, len(order), bs):
            idx = order[a:a + bs]
            ids, attn = self.pad([metas[i][0] for i in idx])
            T = ids.shape[1]
            bi, pi = [], []
            for b, i in enumerate(idx):
                pad = T - len(metas[i][0])
                bi += [b] * len(metas[i][1])
                pi += [p + pad for p in metas[i][1]]
            yield idx, ids, attn, torch.tensor(bi, device=self.device), torch.tensor(pi, device=self.device)

    @torch.no_grad()
    def read(self, rows, metas, lessons=None, capture=None, bs: int = 32, pushed: bool = True,
             upto: Optional[int] = None, feats: bool = True):
        """The model's answer over each row's options (with or without the lessons) and, with feats, its state after
        each option at the lesson layer, after the lessons. Returns X [options, d] fp16, q, j, PE [rows, L], OFF."""
        nopt = np.array([len(m[1]) for m in metas])
        start = np.concatenate([[0], np.cumsum(nopt)[:-1]]).astype(int)
        q = np.repeat(np.arange(len(rows)), nopt)
        j = np.concatenate([np.arange(k) for k in nopt])
        X = None
        PE, OFF = np.zeros((len(rows), L), np.float32), np.zeros((len(rows), L), bool)
        if lessons is not None:
            lessons.on, lessons.upto = pushed, upto
        if capture is not None:
            capture.on = feats
        try:
            for idx, ids, attn, bi, pi in self.batches(rows, metas, bs):
                if lessons is not None:
                    lessons.pos = (bi, pi)
                logits = self.model(input_ids=ids, attention_mask=attn, logits_to_keep=1).logits.float()[:, -1]
                lp = F.log_softmax(logits, -1)
                if feats:
                    f = capture.h[bi, pi].half().cpu().numpy()
                    if X is None:
                        X = np.zeros((int(nopt.sum()), f.shape[1]), np.float16)
                c = 0
                for b, i in enumerate(idx):
                    k = int(nopt[i])
                    if feats:
                        X[start[i]:start[i] + k] = f[c:c + k]
                    c += k
                    codes = self.codes(rows[i])
                    pc = lp[b, codes].exp().cpu().numpy().astype(np.float64)
                    PE[i, :len(codes)] = pc / max(pc.sum(), 1e-12)
                    OFF[i, :len(codes)] = True
        finally:
            if lessons is not None:
                lessons.on, lessons.upto, lessons.pos = True, None, None
            if capture is not None:
                capture.on, capture.h = False, None
        return X, q, j, PE, OFF


def accuracy(P, y):
    return round(float((np.asarray(P).argmax(1) == y).mean()), 4) if len(y) else None
