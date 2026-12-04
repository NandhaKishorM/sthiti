"""Imprint: a model learns a fact by reading it once. Forward passes only; no gradient anywhere.

Learning one fact (question q, answer a, subject s) costs three forward passes of the frozen model:
  1. the plain question                      -> subject key: the state at layer LS on the last token
                                                of the subject's name
  2. the question after reading the fact     -> the states at layer L along the answer, teacher-forced
     (an earlier turn where the model answered a)
  3. the question after reading a non-answer -> the same states after an earlier "I don't know."
The value track is (2) - (3) at every answer position: what reading the fact changes inside the model
at the moment it answers. Learning a thousand facts is three thousand forward passes.

Recall (an added module; no existing weight changes):
  * at layer LS, every prompt position is compared with every stored subject key; the best match above
    tau_s is the fact being asked about (one fact at most, so facts cannot pile up)
  * at layer L, the answer position gets a0 x the fact's first value; while the model's answer matches
    the stored answer token by token, each next position gets a1 x the next value (playback)
  * when no stored subject is in the prompt, nothing is added: the model is exactly the original.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from common import SYSTEM, chat, decoder_layers
from memit import subject_last_token


class Imprint:
    def __init__(
        self,
        model,
        tok,
        ls: int = 8,
        layers: Sequence[int] = (24,),
        maxa: int = 8,
        tau_s: float = 0.85,
        a0: float = 2.0,
        a1: float = 1.0,
        store_dtype=torch.float32,
        key_mode: str = "span",
        playback: str = "follow",
        window: int = 4,
        replay: float = 1.0,
        replay_layers: Optional[Sequence[int]] = None,
        insert_first: bool = False,
    ):
        self.model, self.tok = model, tok
        self.blocks = decoder_layers(model)
        self.ls, self.layers, self.maxa = ls, tuple(layers), maxa
        self.tau_s, self.a0, self.a1 = tau_s, a0, a1
        self.store_dtype = store_dtype
        self.dev = next(model.parameters()).device
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.key_mode = key_mode  # "span": every token of the name; "last": the name's last token
        self.playback = (
            playback  # "follow": stay aligned with the stored answer; "ontrack": stop at the first difference
        )
        self.window = window
        self.insert_first = insert_first  # an unexpected word is first taken as inserted (wait once), then as swapped
        self.replay = replay  # > 0: after the first token, move the state this far toward the reading state
        self.Zf = {}  # L -> n x (maxa+1) x d: the states while reciting after reading (replay only)
        self.replay_layers = tuple(replay_layers) if replay_layers else tuple(layers)
        self.S = None  # (key tokens) x d  subject keys (unit length)
        self.owner = None  # fact index of each key token
        self.count = None  # key tokens per fact
        self.V = {}  # L -> n x (maxa+1) x d value tracks
        self.A = None  # n x (maxa+1) answer token ids, -1 = none
        self.ids = []  # fact ids
        self._hooks = []
        self._mask = None
        self.fired = 0

    # ------------------------------------------------------------------ reading
    def _enc(self, texts: List[str]):
        self.tok.padding_side = "left"
        return self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)

    def _context(self, q: str, said: str) -> str:
        return self.tok.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": q},
                {"role": "assistant", "content": said},
                {"role": "user", "content": q},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _answer_ids(self, a: str) -> List[int]:
        return self.tok(a, add_special_tokens=False)["input_ids"][: self.maxa] + [self.end]

    def _name_positions(self, text: str, subject: str, question: str) -> List[int]:
        """Token positions of the name in the formatted prompt (a leading "the" is not part of it)."""
        import re

        name = subject[4:] if subject.lower().startswith("the ") else subject
        q0 = text.rfind(question)
        m = re.search(re.escape(name), text[q0:], flags=re.IGNORECASE)
        s, e = q0 + m.start(), q0 + m.end()
        enc = self.tok(text, return_offsets_mapping=True, add_special_tokens=False)
        return [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < e and b > s]

    @torch.no_grad()
    def _subject_keys(self, facts: Sequence[Dict], batch: int):
        """Keys: the state at layer ls at every token of the name ("span") or at its last token."""
        keys, owner = [], []
        for s in range(0, len(facts), batch):
            sub = facts[s : s + batch]
            texts = [chat(self.tok, f["question"]) for f in sub]
            e = self._enc(texts)
            T = e["input_ids"].shape[1]
            cap = {}
            h = self.blocks[self.ls].register_forward_hook(
                lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).float())
            )
            try:
                self.model.model(**e)
            finally:
                h.remove()
            for b, (t, f, m) in enumerate(zip(texts, sub, e["attention_mask"])):
                off = T - int(m.sum())
                pos = self._name_positions(t, f["subject"], f["question"])
                if self.key_mode == "last":
                    pos = pos[-1:]
                for p in pos:
                    keys.append(F.normalize(cap["h"][b, off + p], dim=-1))
                    owner.append(s + b)
        return torch.stack(keys), torch.tensor(owner, device=self.dev)

    @torch.no_grad()
    def scan_key_layer(
        self,
        facts: Sequence[Dict],
        layers: Sequence[int] = tuple(range(2, 25, 2)),
        other: str = "check_question",
        batch: int = 64,
    ) -> Dict:
        """Choose the layer that recognises names best, from data the method may use: the name's state in
        the taught question against the same name in the CHECK wording (never the test wording). Two
        forward passes per fact record every candidate layer at once. Picks the best top-1 recognition
        (ties: the wider margin between the right fact and the closest other one)."""
        states = {w: {L: [] for L in layers} for w in ("question", other)}
        for w in states:
            for s in range(0, len(facts), batch):
                sub = facts[s : s + batch]
                texts = [chat(self.tok, f[w]) for f in sub]
                e = self._enc(texts)
                T = e["input_ids"].shape[1]
                pos = torch.tensor(
                    [
                        T - int(m.sum()) + subject_last_token(self.tok, t, f["subject"], f[w])
                        for t, f, m in zip(texts, sub, e["attention_mask"])
                    ],
                    device=self.dev,
                )
                cap, hs = {}, []
                for L in layers:
                    hs.append(
                        self.blocks[L].register_forward_hook(
                            lambda m, i, o, L=L: cap.__setitem__(
                                L,
                                (o[0] if isinstance(o, tuple) else o)[
                                    torch.arange(len(sub), device=self.dev), pos
                                ].float(),
                            )
                        )
                    )
                try:
                    self.model.model(**e)
                finally:
                    for h in hs:
                        h.remove()
                for L in layers:
                    states[w][L].append(F.normalize(cap[L], dim=-1))
        n = len(facts)
        eye = torch.eye(n, dtype=torch.bool, device=self.dev)
        report = {}
        for L in layers:
            M = torch.cat(states[other][L]) @ torch.cat(states["question"][L]).T
            top1 = float((M.argmax(-1) == torch.arange(n, device=self.dev)).float().mean())
            margin = float((M.diag() - M.masked_fill(eye, -2).max(-1).values).mean())
            report[L] = {"top1": round(top1, 4), "margin": round(margin, 4)}
        best = max(layers, key=lambda L: (report[L]["top1"], report[L]["margin"]))
        return {"chosen": best, "by_layer": report}

    @torch.no_grad()
    def _answer_track(self, facts: Sequence[Dict], said: Optional[str], batch: int) -> Dict[int, torch.Tensor]:
        """States at each layer in self.layers along the teacher-forced answer, after reading `said`
        (None = the fact's own answer)."""
        n, d = len(facts), self.blocks[0].mlp.down_proj.out_features
        want = sorted(set(self.layers) | (set(self.replay_layers) if self.replay > 0 else set()))
        out = {L: torch.zeros(n, self.maxa + 1, d, device=self.dev, dtype=self.store_dtype) for L in want}
        for s in range(0, n, batch):
            sub = facts[s : s + batch]
            rows = []
            for f in sub:
                p = self.tok(
                    self._context(f["question"], f["answer"] if said is None else said), add_special_tokens=False
                )["input_ids"]
                a = self._answer_ids(f["answer"])
                rows.append((p + a, len(p), len(a)))
            T = max(len(r[0]) for r in rows)
            ids = torch.full((len(rows), T), self.tok.pad_token_id, device=self.dev)
            mask = torch.zeros_like(ids)
            for b, (x, _, _) in enumerate(rows):
                ids[b, T - len(x) :] = torch.tensor(x, device=self.dev)
                mask[b, T - len(x) :] = 1
            cap, hs = {}, []
            for L in want:
                hs.append(
                    self.blocks[L].register_forward_hook(
                        lambda m, i, o, L=L: cap.__setitem__(L, (o[0] if isinstance(o, tuple) else o))
                    )
                )
            try:
                self.model.model(input_ids=ids, attention_mask=mask)
            finally:
                for h in hs:
                    h.remove()
            for b, (x, lp, la) in enumerate(rows):
                first = T - len(x) + lp - 1
                for L in want:
                    out[L][s + b, :la] = cap[L][b, first : first + la].to(self.store_dtype)
        return out

    def learn(self, facts: Sequence[Dict], batch: int = 64) -> Dict:
        """Three forward passes per fact. Returns timing."""
        sync = (lambda: torch.cuda.synchronize()) if self.dev.type == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        S, owner = self._subject_keys(facts, batch)
        t1 = time.perf_counter()
        fact_track = self._answer_track(facts, None, batch)
        t2 = time.perf_counter()
        ctrl_track = self._answer_track(facts, "I don't know.", batch)
        sync()
        t3 = time.perf_counter()
        A = torch.full((len(facts), self.maxa + 1), -1, dtype=torch.long, device=self.dev)
        for j, f in enumerate(facts):
            a = self._answer_ids(f["answer"])
            A[j, : len(a)] = torch.tensor(a, device=self.dev)
        V = {L: fact_track[L] - ctrl_track[L] for L in self.layers}
        Zf = {L: fact_track[L] for L in self.replay_layers} if self.replay > 0 else {}
        if self.S is None:
            self.S, self.owner, self.V, self.A, self.Zf = S, owner, V, A, Zf
        else:  # learning more facts later just appends
            owner = owner + self.A.shape[0]
            self.S, self.owner = torch.cat([self.S, S]), torch.cat([self.owner, owner])
            self.V = {L: torch.cat([self.V[L], V[L]]) for L in self.layers}
            self.Zf = {L: torch.cat([self.Zf[L], Zf[L]]) for L in Zf} if Zf else {}
            self.A = torch.cat([self.A, A])
        self.count = torch.bincount(self.owner, minlength=self.A.shape[0]).clamp(min=1).float()
        self.ids += [f.get("id", str(i)) for i, f in enumerate(facts)]
        return {
            "facts": len(facts),
            "seconds": round(t3 - t0, 3),
            "subject_keys_s": round(t1 - t0, 3),
            "read_fact_s": round(t2 - t1, 3),
            "read_control_s": round(t3 - t2, 3),
            "forward_passes": 3 * len(facts),
        }

    def forget(self, drop: Sequence[int]) -> Dict:
        """Remove facts (by position in the order they were learned): their keys, value tracks and answer
        tokens are deleted, so recall can never fire for them again; every other fact is untouched."""
        t0 = time.perf_counter()
        n = self.A.shape[0]
        drop = set(int(i) for i in drop)
        keep = [i for i in range(n) if i not in drop]
        remap = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        remap[torch.tensor(keep, device=self.dev)] = torch.arange(len(keep), device=self.dev)
        tok_keep = remap[self.owner] >= 0
        self.S, self.owner = self.S[tok_keep], remap[self.owner[tok_keep]]
        idx = torch.tensor(keep, device=self.dev)
        self.V = {L: v[idx] for L, v in self.V.items()}
        self.Zf = {L: z[idx] for L, z in self.Zf.items()}
        self.A = self.A[idx]
        self.ids = [self.ids[i] for i in keep]
        self.count = torch.bincount(self.owner, minlength=self.A.shape[0]).clamp(min=1).float()
        return {"removed": len(drop), "left": len(keep), "seconds": round(time.perf_counter() - t0, 4)}

    # ------------------------------------------------------------------ recall
    def set_mask(self, enc) -> None:
        """Called before each generate() with the batch's encoding (left padding)."""
        self._mask = enc["attention_mask"]

    def attach(self) -> None:
        self.detach()
        self._state = {"fact": None, "step": 0, "track": None, "tok": None, "ptr": None, "miss": None}
        self._hooks = [
            self.model.model.register_forward_pre_hook(self._ids, with_kwargs=True),
            self.blocks[self.ls].register_forward_hook(self._grab),
        ]
        for L in sorted(set(self.layers) | (set(self.replay_layers) if self.replay > 0 else set())):
            self._hooks.append(self.blocks[L].register_forward_hook(lambda m, i, o, L=L: self._inject(L, o)))

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _ids(self, m, args, kwargs):
        self._state["tok"] = kwargs.get("input_ids", args[0] if args else None)

    def _grab(self, m, i, o):
        st = self._state
        h = o[0] if isinstance(o, tuple) else o
        if h.shape[1] > 1:  # reading a prompt
            sim = F.normalize(h.float(), dim=-1) @ self.S.T.float()  # B x T x key tokens
            mask = self._mask
            if mask is not None and tuple(mask.shape) == tuple(h.shape[:2]):
                sim = sim.masked_fill(~mask.bool()[:, :, None], -2)
            per_key = sim.max(1).values  # B x key tokens
            sig = (
                torch.zeros(h.shape[0], self.A.shape[0], device=h.device).index_add_(1, self.owner, per_key)
                / self.count
            )  # B x facts: whole name found?
            best = sig.argmax(-1)
            ok = sig[torch.arange(h.shape[0], device=h.device), best] > self.tau_s
            st["fact"] = torch.where(ok, best, torch.full_like(best, -1))
            st["track"] = ok.clone()
            st["step"] = 0
            st["ptr"] = torch.zeros_like(best)  # index of the next stored token expected
            st["miss"] = [0] * int(best.shape[0])
            self.fired += int(ok.sum())
        elif st["fact"] is not None:  # one generated token
            st["step"] += 1
            prev = st["tok"][:, -1] if st["tok"] is not None else None
            k = st["step"] - 1
            if self.playback == "ontrack":
                if prev is None or k >= self.A.shape[1]:
                    st["track"] = torch.zeros_like(st["track"])
                else:
                    st["track"] = st["track"] & (prev == self.A[st["fact"].clamp(min=0), k])
                st["ptr"] = torch.full_like(st["ptr"], st["step"])
            elif prev is not None:
                # follow along: find where in the stored answer the model is, a few tokens around the
                # expected place (it may skip, insert or swap a word); move on by one when lost
                ptr, act = st["ptr"].tolist(), st["track"].tolist()
                facts, g = st["fact"].tolist(), prev.tolist()
                for b in range(len(ptr)):
                    if not act[b]:
                        continue
                    row = self.A[facts[b]].tolist()
                    m = sum(1 for x in row if x >= 0)
                    p = ptr[b]
                    order = list(range(p, min(m, p + self.window + 1))) + [j for j in (p - 1, p - 2) if 0 <= j < m]
                    hit = next((j for j in order if row[j] == g[b]), None)
                    if hit is not None:
                        ptr[b], st["miss"][b] = hit + 1, 0
                    elif self.insert_first and st["miss"][b] == 0:
                        st["miss"][b] = 1  # an inserted word: still expect the same stored token
                    else:
                        ptr[b], st["miss"][b] = p + 1, 0  # a swapped word: move on
                    if ptr[b] >= m:
                        act[b] = False
                st["ptr"] = torch.tensor(ptr, device=st["ptr"].device)
                st["track"] = torch.tensor(act, device=st["track"].device)

    def _inject(self, L, o):
        st = self._state
        if st["fact"] is None:
            return o
        h = o[0] if isinstance(o, tuple) else o
        k = st["step"]
        on = st["fact"] >= 0
        idx = st["fact"].clamp(min=0)
        if k == 0:
            if L not in self.layers:
                return o
            add = self.a0 * self.V[L][idx, 0].float() / len(self.layers)
        else:
            p = st["ptr"].clamp(max=self.maxa)
            on = on & st["track"] & (st["ptr"] <= self.maxa) & (self.A[idx, p] >= 0)
            if self.replay > 0:
                if L not in self.Zf:
                    return o
                # move toward the state the model had while reciting after reading the fact
                add = self.replay * (self.Zf[L][idx, p].float() - h[:, -1].float())
            else:
                if L not in self.layers:
                    return o
                add = self.a1 * self.V[L][idx, p].float() / len(self.layers)
        if not bool(on.any()):
            return o
        h = h.clone()
        h[:, -1] += (add * on[:, None].float()).to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

    # ------------------------------------------------------------------ the artifact
    def size_bytes(self) -> int:
        n = self.S.numel() * self.S.element_size() + self.A.numel() * 4 + self.owner.numel() * 4
        return n + sum(v.numel() * v.element_size() for v in list(self.V.values()) + list(self.Zf.values()))

    def save(self, path: str) -> None:
        from safetensors.torch import save_file

        os.makedirs(path, exist_ok=True)
        t = {
            "S": self.S.contiguous().cpu(),
            "owner": self.owner.to(torch.int32).cpu(),
            "A": self.A.to(torch.int32).cpu(),
        }
        for L, v in self.V.items():
            t["V%d" % L] = v.to(torch.float16).contiguous().cpu()
        for L, z in self.Zf.items():
            t["Z%d" % L] = z.to(torch.float16).contiguous().cpu()
        save_file(t, os.path.join(path, "imprint.safetensors"))
        with open(os.path.join(path, "imprint.json"), "w") as f:
            json.dump(
                {
                    "ls": self.ls,
                    "layers": list(self.layers),
                    "maxa": self.maxa,
                    "tau_s": self.tau_s,
                    "key_mode": self.key_mode,
                    "playback": self.playback,
                    "window": self.window,
                    "replay": self.replay,
                    "a0": self.a0,
                    "a1": self.a1,
                    "facts": len(self.ids),
                },
                f,
                indent=1,
            )
