"""The `Sthiti` class: a language model that keeps learning by writing each new fact into two new neurons."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import torch

from . import model as M
from .fit import default_texts, fit_values
from .memory import Bank, Calibration, D, Memory, attach, dense_triple, grow
from .selflearn import quiz, sentences, to_facts

FORMAT = "sthiti.memory/1"
CALIBRATION_FORMAT = "sthiti.calibration/1"


@dataclass
class Learned:
    """What happened to one fact."""

    subject: str
    question: str
    answer: str
    written: bool                   # the subject's neurons are on
    note: str = ""                  # why not, or what else changed
    loss_before: float = float("nan")
    loss_after: float = float("nan")
    switched_off: List[str] = field(default_factory=list)   # other subjects this one switched off
    source: Optional[str] = None


class Sthiti:
    """A causal language model that keeps learning, one fact at a time, with or without an answer key.

    Each subject it learns about gets two new feed-forward neurons at one early layer: a key that recognises the
    subject's name, a threshold that keeps the pair silent on everything else, and a value that makes the model give
    the answer. The model's own weights never change, so everything it already knew stays as it was.

        s = Sthiti("Qwen/Qwen3.5-0.8B")
        s.learn("Where was Lotte Tarraen born?", "Vienna", subject="Lotte Tarraen")
        s.read("Mirela Okafor wrote the novel Salt Roads.")      # no answer key: it quizzes and checks itself
        s.ask("Who wrote Salt Roads?")
        s.save("memory.sthiti")
    """

    def __init__(self, model="Qwen/Qwen3.5-0.8B", tokenizer=None, *, layer: Optional[int] = None,
                 device: Optional[str] = None, dtype=None, system: str = M.SYSTEM, steps: int = 20,
                 lr_rel: float = 0.1, cap_rel: float = 2.5, value_batch: int = 16,
                 negatives: Optional[Sequence[str]] = None, cache_dir: Optional[str] = None, verbose: bool = True):
        self._cacheable = isinstance(model, str)       # a loaded model object may not match its name's weights
        self.model, self.tok, self.model_name = M.load(model, tokenizer, device, dtype)
        layers = M.decoder_layers(self.model)
        self.n_layers = len(layers)
        self.layer = M.default_layer(self.n_layers) if layer is None else int(layer)
        if not 0 <= self.layer < self.n_layers:
            raise ValueError("layer %d is outside 0..%d" % (self.layer, self.n_layers - 1))
        self.block = layers[self.layer]
        self.ffn = M.find_ffn(self.block)
        self.d = M.hidden_size(self.model)
        self.system = system
        self.steps, self.lr_rel, self.cap_rel, self.value_batch = steps, lr_rel, cap_rel, value_batch
        self.negatives = list(negatives) if negatives is not None else None
        self.cache_dir = cache_dir or os.environ.get("STHITI_CACHE") or os.path.join(
            os.path.expanduser("~"), ".cache", "sthiti")
        self.verbose = verbose
        self.end_ids = M.turn_end(self.tok)
        self.memory = Memory(self.d)
        self._calib: Optional[Calibration] = None
        self._mu: Optional[torch.Tensor] = None          # the memory's frame: fixed by the first calibration
        self._cdir: Optional[torch.Tensor] = None
        self.bank = Bank(torch.zeros(0, self.d), torch.zeros(self.d), torch.zeros(0, self.d)).to(self.model.device)
        self._hook = attach(self.ffn, self.bank)

    # ------------------------------------------------------------------------------------------------ helpers
    def log(self, *a) -> None:
        if self.verbose:
            print("[sthiti]", *a, file=sys.stderr, flush=True)

    def calibration_id(self) -> str:
        texts = "default" if self.negatives is None else hashlib.sha1("\n\0".join(self.negatives).encode()).hexdigest()
        ident = {"format": CALIBRATION_FORMAT, "model": self.model_name, "layer": self.layer, "system": self.system,
                 "texts": texts, "hidden": self.d}
        return hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:20]

    def calibration(self) -> Calibration:
        """What the neurons must stay silent on, read once per model and layer and kept in the cache directory."""
        if self._calib is not None:
            return self._calib
        path = os.path.join(self.cache_dir, "calibration", self.calibration_id() + ".safetensors")
        if self._cacheable and os.path.exists(path):
            from safetensors import safe_open

            with safe_open(path, "pt") as f:
                meta = f.metadata()
                t = {k: f.get_tensor(k) for k in f.keys()}
            self._calib = Calibration(t["neg"], t["neg_text"], json.loads(meta["texts"]), mu=t["mu"], cdir=t["cdir"],
                                      snr=float(meta["snr"]), S_chol=t["S_chol"])
        else:
            t0 = time.perf_counter()
            texts = self.negatives if self.negatives is not None else default_texts(self.tok, self.system)
            self.log("reading %d texts at layer %d to learn what to stay silent on (once per model)" %
                     (len(texts), self.layer))
            neg, tid = M.ffn_inputs_all(self.model, self.tok, self.ffn, texts)
            self._calib = Calibration(neg, tid, texts)
            self.log("%d tokens in %.0f s" % (len(neg), time.perf_counter() - t0))
            if self._cacheable:
                from safetensors.torch import save_file

                os.makedirs(os.path.dirname(path), exist_ok=True)
                save_file(self._calib.tensors(), path, metadata={
                    "format": CALIBRATION_FORMAT, "model": self.model_name, "layer": str(self.layer),
                    "snr": str(self._calib.snr), "texts": json.dumps(self._calib.texts)})
        if self._mu is None:
            self._mu, self._cdir = self._calib.mu.clone(), self._calib.cdir.clone()
        return self._calib

    def _rebuild(self, exclude: Sequence[int] = ()) -> None:
        mem = self.memory
        if len(mem) == 0 or self._mu is None:
            self.bank.set(torch.zeros(0, self.d), torch.zeros(self.d), torch.zeros(0, self.d))
            return
        mask = mem.active().clone()
        for i in exclude:
            mask[i] = False
        self.bank.set(mem.gates(self._mu, self._cdir, mask), self._cdir, mem.V[mask])

    def subject_of(self, question: str) -> str:
        """Ask the model which name the question is about (used when no subject is given)."""
        p = M.chat(self.tok, "Which name or title is this question about? Reply with only that name, exactly as "
                   "written in the question.\n\nQuestion: %s" % question, system=None)
        out = M.generate(self.model, self.tok, [p], 24)[0].strip().split("\n")[0].strip().strip("\"'.?")
        i = question.lower().find(out.lower()) if out else -1
        if i < 0:
            raise ValueError("could not tell what %r is about; pass subject=..." % question)
        return question[i:i + len(out)]

    @staticmethod
    def _value_wordings(f: Dict) -> List[str]:
        return [f["question"], "Answer briefly. " + f["question"]] + list(f.get("rephrasings", []))

    def _blocker(self, i: int) -> str:
        """Why subject i cannot be told apart: the stored name that scores highest under its key, or ordinary text."""
        mem = self.memory
        others = mem.K_owner != i
        if others.any():
            sc = (mem.K[others] - self._mu) @ mem.W[i]
            j = int(sc.argmax())
            if sc[j] >= mem.lo[i]:
                return mem.entries[int(mem.K_owner[others][j])]["subject"]
        return "ordinary text"

    def _fit(self, ids: Sequence[int]) -> Dict[int, tuple]:
        """Fit the values of subjects `ids` with every other subject's neurons in place."""
        mem = self.memory
        if not ids:
            return {}
        self._rebuild(exclude=ids)
        items = [(mem.entries[i]["subject"], [(w, f["answer"]) for f in mem.entries[i]["facts"]
                                               for w in self._value_wordings(f)]) for i in ids]
        V, lb, la = fit_values(self.model, self.tok, self.block, self.ffn, items, steps=self.steps,
                               lr_rel=self.lr_rel, cap_rel=self.cap_rel, batch=self.value_batch, system=self.system,
                               end_ids=self.end_ids)
        out = {}
        for k, i in enumerate(ids):
            mem.V[i] = V[k]
            out[i] = (float(lb[k]), float(la[k]))
        return out

    # ------------------------------------------------------------------------------------------------ learning
    def learn(self, question: str, answer: str, subject: Optional[str] = None,
              rephrasings: Optional[Sequence[str]] = None) -> Learned:
        """Learn one fact with its answer. `subject` is the name the question is about (asked of the model if left
        out); `rephrasings` are optional other wordings that name the subject."""
        return self.learn_many([{"question": question, "answer": answer, "subject": subject,
                                 "rephrasings": rephrasings}])[0]

    def learn_many(self, items: Iterable[Dict]) -> List[Learned]:
        """Learn facts given as dicts with question, answer and optionally subject, rephrasings and source."""
        t0 = time.perf_counter()
        cal = self.calibration()
        mem, mu = self.memory, self._mu
        was_on = {mem.entries[i]["subject"] for i in range(len(mem)) if bool(mem.active()[i])}
        todo = []
        for it in items:                                  # check everything before changing anything
            q, a = str(it["question"]).strip(), str(it["answer"]).strip()
            if not q or not a:
                raise ValueError("every fact needs a question and an answer")
            subj = (it.get("subject") or "").strip() or self.subject_of(q)
            reph = [str(r).strip() for r in (it.get("rephrasings") or []) if str(r).strip()]
            for w in [q] + reph:
                if subj.lower() not in w.lower():
                    raise ValueError("the subject %r must appear in every wording; it is not in %r" % (subj, w))
            fact = {"question": q, "answer": a, "rephrasings": reph}
            if it.get("source"):
                fact["source"] = it["source"]
            todo.append((subj, fact))
        rows, touched = [], []
        for subj, fact in todo:
            i = mem.find(subj)
            if i is None:
                i = mem.add_entry(subj)
            mem.entries[i]["facts"].append(fact)
            rows.append((i, fact))
            if i not in touched:
                touched.append(i)
        if not touched:
            return []

        # keys: the layer's input at the subject's last token; one key direction per subject
        new_keys, new_owner = [], []
        for i in touched:
            e = mem.entries[i]
            subj = e["subject"]
            taught = [f["question"] for f in e["facts"]]
            thresh = [w for f in e["facts"] for w in [f["question"]] + f["rephrasings"][:1]]
            words = list(dict.fromkeys(taught + thresh))
            prompts = [M.chat(self.tok, w, self.system) for w in words]
            pos = [M.subject_last_token(self.tok, p, subj, w) for p, w in zip(prompts, words)]
            ks = M.ffn_inputs_at(self.model, self.tok, self.ffn, prompts, pos)
            kt = ks[[words.index(w) for w in taught]]
            kth = ks[[words.index(w) for w in dict.fromkeys(thresh)]]
            w = cal.keys(kt.mean(0, keepdim=True))[0]
            mem.W[i] = w
            mem.lo[i] = ((kth - mu) @ w).min()
            mem.set_keys(i, kth)
            new_keys.append(kth)
            new_owner.append(torch.full((len(kth),), i, dtype=torch.long))
        idx = torch.tensor(touched)
        mem.hi_base[idx] = cal.ceiling(mem.W[idx], [mem.entries[i]["subject"] for i in touched], mu)
        mem.raise_ceilings(mu, touched, torch.cat(new_keys), torch.cat(new_owner))

        # values: fitted for the subjects that can be told apart, with every other subject's neurons in place
        active = mem.active()
        losses = self._fit([i for i in touched if bool(active[i])])
        self._rebuild()

        now_on = {mem.entries[i]["subject"] for i in range(len(mem)) if bool(active[i])}
        lost = sorted(was_on - now_on)
        out = []
        for i, f in rows:
            subj = mem.entries[i]["subject"]
            on = bool(active[i])
            note = "" if on else "switched off: cannot be told apart from %s" % self._blocker(i)
            lb, la = losses.get(i, (float("nan"), float("nan")))
            out.append(Learned(subj, f["question"], f["answer"], on, note, lb, la, lost, f.get("source")))
        self.log("%d fact(s), %d subject(s) in %.1f s" % (len(rows), len(touched), time.perf_counter() - t0))
        return out

    def read(self, text: str) -> List[Learned]:
        """Learn from plain text with no answer key: per sentence, the model writes study questions with answers,
        keeps the ones it answers the same way with the sentence in front of it, and learns those."""
        return self.read_many([text])

    def read_many(self, texts: Iterable[str]) -> List[Learned]:
        sents = [s for t in texts for s in sentences(t)]
        if not sents:
            return []
        kept = quiz(self.model, self.tok, sents, self.system)
        items, skipped = [], []
        for s, k in zip(sents, kept):
            fs = to_facts(s, k)
            items += fs
            if not fs:
                skipped.append(Learned("", "", "", False, "no study question passed its own check", source=s))
        return self.learn_many(items) + skipped

    def forget(self, subject: str) -> bool:
        """Remove everything learned about a subject. Subjects it had switched off come back."""
        mem = self.memory
        i = mem.find(subject)
        if i is None:
            return False
        mem.remove(i)
        if len(mem) and self._mu is not None:
            mem.recompute_ceilings(self._mu)
            active = mem.active()
            back = [j for j in range(len(mem)) if bool(active[j]) and float(mem.V[j].abs().sum()) == 0.0]
            self._fit(back)
        self._rebuild()
        return True

    # ------------------------------------------------------------------------------------------------ using it
    def ask(self, question: str, max_new_tokens: int = 32) -> str:
        return self.ask_many([question], max_new_tokens)[0]

    def ask_many(self, questions: Sequence[str], max_new_tokens: int = 32) -> List[str]:
        """Greedy answers (first line) in the format the facts were learned in."""
        out = M.generate(self.model, self.tok, [M.chat(self.tok, q, self.system) for q in questions], max_new_tokens)
        return [o.strip().split("\n")[0].strip() for o in out]

    def facts(self) -> List[Dict]:
        mem = self.memory
        active = mem.active() if len(mem) else torch.zeros(0, dtype=torch.bool)
        return [{"subject": e["subject"], **f, "on": bool(active[i])} for i, e in enumerate(mem.entries)
                for f in e["facts"]]

    def stats(self) -> Dict:
        mem = self.memory
        n_on = int(mem.active().sum()) if len(mem) else 0
        esize = torch.finfo(next(self.model.parameters()).dtype).bits // 8
        return {"model": self.model_name, "layer": self.layer, "subjects": len(mem),
                "facts": sum(len(e["facts"]) for e in mem.entries), "on": n_on, "switched_off": len(mem) - n_on,
                "neurons": 2 * n_on, "added_parameters": 6 * self.d * n_on,
                "export_added_bytes": 6 * self.d * n_on * self.n_layers * esize}

    # ------------------------------------------------------------------------------------------------ files
    def save(self, path: str) -> None:
        """Everything learned in one small file: the facts as text, and the keys, thresholds and values."""
        from safetensors.torch import save_file

        from . import __version__

        mem = self.memory
        t = {"W": mem.W, "lo": mem.lo, "hi_base": mem.hi_base, "hi": mem.hi, "V": mem.V, "on": mem.on.to(torch.uint8),
             "K": mem.K, "K_owner": mem.K_owner}
        if self._mu is not None:
            t.update({"mu": self._mu, "cdir": self._cdir})
        t = {k: v.contiguous().clone() for k, v in t.items()}
        meta = {"format": FORMAT, "sthiti": __version__, "model": self.model_name, "layer": str(self.layer),
                "hidden_size": str(self.d), "system": self.system, "calibration": self.calibration_id(),
                "entries": json.dumps(mem.entries)}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        save_file(t, path, metadata=meta)

    @classmethod
    def load(cls, path: str, model=None, tokenizer=None, **kwargs) -> "Sthiti":
        """Load a memory. With no `model`, or the same one, the neurons are restored as saved. With another model
        the facts are learned again on it (model switching)."""
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            meta = f.metadata() or {}
            t = {k: f.get_tensor(k) for k in f.keys()}
        if meta.get("format") != FORMAT:
            raise ValueError("%s is not a Sthiti memory file" % path)
        entries = json.loads(meta["entries"])
        same = model is None or M.name_of(model) == meta["model"]
        kwargs.setdefault("system", meta.get("system", M.SYSTEM))
        if same:
            kwargs.setdefault("layer", int(meta["layer"]))
        s = cls(meta["model"] if model is None else model, tokenizer, **kwargs)
        if same and s.d == int(meta["hidden_size"]) and s.layer == int(meta["layer"]):
            mem = s.memory
            mem.entries = entries
            mem.W, mem.lo, mem.hi_base, mem.hi, mem.V = t["W"], t["lo"], t["hi_base"], t["hi"], t["V"]
            mem.on, mem.K, mem.K_owner = t["on"].bool(), t["K"], t["K_owner"].long()
            if "mu" in t:
                s._mu, s._cdir = t["mu"], t["cdir"]
            s._rebuild()
        else:
            s.relearn(entries)
        return s

    def relearn(self, entries: List[Dict]) -> List[Learned]:
        """Learn a list of saved subjects and facts again on this model."""
        items = [{"subject": e["subject"], **f} for e in entries for f in e["facts"]]
        self.log("learning %d fact(s) again on %s" % (len(items), self.model_name))
        return self.learn_many(items)

    def switch(self, model, tokenizer=None, **kwargs) -> "Sthiti":
        """The same facts in another model: a new Sthiti on `model` that has learned them all again."""
        kwargs.setdefault("system", self.system)
        s = type(self)(model, tokenizer, **kwargs)
        s.relearn(self.memory.entries)
        return s

    @torch.no_grad()
    def export(self, path: str) -> str:
        """Write a plain checkpoint with the neurons inside the model (dense gated feed-forward layers with SiLU only).
        Every layer gets the same number of extra neurons, zeros except in the learning layer, so the checkpoint
        keeps one feed-forward width and loads with `transformers` alone."""
        tc = M.text_config(self.model)
        act = str(getattr(tc, "hidden_act", getattr(tc, "hidden_activation", ""))).lower()
        if act not in ("silu", "swish"):
            raise ValueError("export needs SiLU feed-forward layers (this model uses %r); keep the memory file" % act)
        layers = M.decoder_layers(self.model)
        ffns = [M.find_ffn(b) for b in layers]
        width = getattr(tc, "intermediate_size", None)
        for f in ffns:
            names, mods = dense_triple(f)
            if names is None or not isinstance(width, int) or mods[0].out_features != width:
                raise ValueError("export needs dense gated feed-forward layers of one width; keep the memory file")
        mem = self.memory
        mask = mem.active() if len(mem) else torch.zeros(0, dtype=torch.bool)
        n = int(mask.sum())
        saved = [(f, {nm: getattr(f, nm) for nm in dense_triple(f)[0]}) for f in ffns]
        self._hook.remove()
        try:
            if n:
                G = mem.gates(self._mu, self._cdir, mask)
                V = mem.V[mask]
                for f in ffns:
                    start = grow(f, 2 * n)
                (gn, un, dn), (g, u, d) = dense_triple(self.ffn)
                dt, dev = g.weight.dtype, g.weight.device
                cd = self._cdir.to(dev, torch.float32)
                g.weight[start:start + n] = G.to(dev).to(dt)
                g.weight[start + n:start + 2 * n] = (G.to(dev) - D * cd[None, :]).to(dt)
                u.weight[start:start + 2 * n] = cd.to(dt)[None, :].expand(2 * n, -1)
                d.weight[:, start:start + n] = (V.T.to(dev) / D).to(dt)
                d.weight[:, start + n:start + 2 * n] = (-V.T.to(dev) / D).to(dt)
                tc.intermediate_size = width + 2 * n
            self.model.save_pretrained(path)
            self.tok.save_pretrained(path)
        finally:
            tc.intermediate_size = width
            for f, mods in saved:
                for nm, m in mods.items():
                    setattr(f, nm, m)
            self._hook = attach(self.ffn, self.bank)
        return path
