"""Teach a Hugging Face model new facts, one question and answer at a time, by editing its own weights.

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import sthiti

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")

    for item in stream:                                    # {"question": "...", "answer": "..."}
        sthiti.learn(model, tokenizer, item)

    model.save_pretrained("qwen-with-facts")                # a plain checkpoint: AutoModelForCausalLM loads it

Each subject gets two new neurons in one early feed-forward layer: they recognise the subject's name, stay silent on
everything else, and add the answer when the name appears. The model's existing weights are never changed. Every
layer is widened by the same amount (zeros except in the learning layer) so the checkpoint keeps one feed-forward
width, and what learning needs next is kept in `config.sthiti`, so a saved model can keep learning after it is loaded
again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import torch

from . import model as M
from .fit import default_texts, fit_values
from .memory import Calibration, D, Memory, dense_triple, grow
from .selflearn import quiz, sentences, to_facts

KEY = "sthiti"
FORMAT = 3
# General prompts whose answers a new fact must leave as they were (the model's other knowledge of the subject).
PRESERVE = ("Tell me about {s}.", "What is {s} known for?")
PRESERVE_TOKENS = 24
PRESERVE_WEIGHT = 16.0
STEPS = 40
# Options that may change on any call, not only the first.
LIVE = {"preserve": bool, "preserve_weight": float}
# A subject must be a name. A question word or other function word, or a string found in more than this share of the
# ordinary text read at calibration, would switch its neurons on all over ordinary text.
COMMON_SHARE = 0.05
FUNCTION_WORDS = frozenset(
    "what who whom whose which where when why how the a an in on at by for of to from with and or but nor is was are "
    "were be been it its this that these those he she they we you i his her their our your my".split())
CALIBRATION_FORMAT = "sthiti.calibration/1"
log = logging.getLogger("sthiti")
_OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
_STATES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_CREATE = threading.Lock()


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
    seconds: float = float("nan")
    source: Optional[str] = None


def learn(model, tokenizer, item: Union[Dict, str], **options) -> List[Learned]:
    """Learn one item into the model's weights and return what happened.

    `item` is a dict or a JSON string: {"question": ..., "answer": ...}, optionally with "subject" (the name the
    question is about; asked of the model when missing). An item with only {"text": ...} is learned without an answer
    key: the model writes its own study questions about each sentence, keeps the ones it answers the same way with the
    sentence in front of it, and learns those.

    Options, used on the first item and kept in `config.sthiti`: layer (default a fifth of the way up), system (the
    system prompt facts are learned and asked under; default none), steps (40), negatives (texts the neurons must
    stay silent on; default WikiText-103 and PopQA), preserve (default False; True: while a fact is fitted, "Tell me
    about {subject}." and "What is {subject} known for?" must go on as the model answered them before, which protects
    what the model knows about a subject it is taught a new fact about, at a large cost on facts it had wrong),
    preserve_weight (16.0), cache_dir. preserve and preserve_weight may also be changed on any later call.

    A subject that is a question word or other function word, or that appears in more than 5% of the ordinary text
    read at calibration, is refused with ValueError: its neurons would switch on all over ordinary text.
    """
    if isinstance(item, str):
        item = json.loads(item)
    st = _state(model, tokenizer, options)
    with st.lock:
        st.cfg.update({k: t(options[k]) for k, t in LIVE.items() if options.get(k) is not None})
        if not item.get("question") and item.get("text"):
            return st.read(model, tokenizer, str(item["text"]))
        return [st.learn(model, tokenizer, item)]


def facts(model) -> List[Dict]:
    """Every fact the model has learned, with its subject."""
    cfg = getattr(model.config, KEY, None) or {}
    return [{"subject": e["subject"], **f} for e in cfg.get("subjects", []) for f in e["facts"]]


def forget(model, tokenizer, subject: str) -> bool:
    """Remove everything learned about a subject; its neurons are zeroed. Subjects it had switched off come back."""
    st = _state(model, tokenizer, {})
    with st.lock:
        return st.forget(model, tokenizer, subject)


def stats(model) -> Dict:
    """Counts and sizes: subjects, facts, how many are on, the extra neurons per layer, and seconds per fact."""
    cfg = getattr(model.config, KEY, None) or {}
    width = M.text_config(model).intermediate_size
    out = {"subjects": len(cfg.get("subjects", [])), "facts": len(facts(model)), "layer": cfg.get("layer"),
           "added_neurons_per_layer": width - cfg.get("base_width", width), "progress": cfg.get("progress", 0)}
    st = _STATES.get(model)
    if st is not None and st.memory.n:
        on = int(st.memory.active().sum())
        out.update({"on": on, "switched_off": st.memory.n - on,
                    "seconds_per_fact": round(st.seconds / max(1, st.learned), 4)})
    return out


def _state(model, tokenizer, options: Dict) -> "_State":
    with _CREATE:
        st = _STATES.get(model)
        if st is None:
            st = _State(model, tokenizer, options)
            _STATES[model] = st
        return st


class _State:
    """What learning needs besides the weights; rebuilt from them and `config.sthiti` after the model is reloaded."""

    def __init__(self, model, tok, options: Dict):
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if not getattr(tok, "is_fast", False):
            raise ValueError("a fast tokenizer is needed (it reports where each token sits in the text)")
        layers = M.decoder_layers(model)
        tc = M.text_config(model)
        cfg = getattr(model.config, KEY, None)
        if cfg is None:
            layer = options.get("layer")
            cfg = {"format": FORMAT, "layer": M.default_layer(len(layers)) if layer is None else int(layer),
                   "system": options.get("system"), "steps": int(options.get("steps", STEPS)),
                   "lr_rel": float(options.get("lr_rel", 0.1)), "cap_rel": float(options.get("cap_rel", 2.5)),
                   "base_model": M.name_of(model), "base_width": int(tc.intermediate_size), "slots": 0,
                   "free": [], "subjects": [], "progress": 0, "preserve": bool(options.get("preserve", False)),
                   "preserve_weight": float(options.get("preserve_weight", PRESERVE_WEIGHT)),
                   "negatives": "default" if options.get("negatives") is None else _digest(options["negatives"])}
        self.cfg = cfg
        self.layer = int(cfg["layer"])
        self.ffns = [M.find_ffn(b) for b in layers]
        self.ffn, self.block = self.ffns[self.layer], layers[self.layer]
        _check(self.ffns, tc)
        self.d = M.hidden_size(model)
        self.system = cfg.get("system")
        self.negatives = options.get("negatives")
        self.cache_dir = options.get("cache_dir") or os.environ.get("STHITI_CACHE") or os.path.join(
            os.path.expanduser("~"), ".cache", "sthiti")
        dev = next(model.parameters()).device
        self.memory = Memory(self.d, dev if dev.type == "cuda" else "cpu")
        self.memory.entries = cfg["subjects"]                 # one list: the config's journal is the memory's
        self.end_ids = M.turn_end(tok)
        self.lock = threading.RLock()
        self.calib: Optional[Calibration] = None
        self.mu = self.cdir = None
        self.seconds, self.learned = 0.0, 0
        model.config.sthiti = cfg
        if cfg["subjects"]:
            self.rebuild(model, tok)

    # ------------------------------------------------------------------------------------------------ calibration
    def calibration(self, model, tok) -> Calibration:
        if self.calib is not None:
            return self.calib
        ident = {"format": CALIBRATION_FORMAT, "model": self.cfg["base_model"], "layer": self.layer,
                 "system": self.system, "negatives": self.cfg["negatives"], "hidden": self.d,
                 "weights": _fingerprint(model, self.layer)}
        path = os.path.join(self.cache_dir, "calibration",
                            hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:20] + ".safetensors")
        dev = self.memory.device
        if os.path.exists(path):
            from safetensors import safe_open

            with safe_open(path, "pt") as f:
                meta = f.metadata()
                t = {k: f.get_tensor(k) for k in f.keys()}
            self.calib = Calibration(t["neg"], t["neg_text"], json.loads(meta["texts"]), mu=t["mu"], cdir=t["cdir"],
                                     snr=float(meta["snr"]), S_chol=t["S_chol"], device=dev)
        else:
            t0 = time.perf_counter()
            texts = self.negatives if self.negatives is not None else default_texts(tok, self.system)
            log.info("reading %d texts at layer %d to learn what to stay silent on (once per model)",
                     len(texts), self.layer)
            neg, tid = M.ffn_inputs_all(model, tok, self.ffn, texts)
            self.calib = Calibration(neg, tid, texts, device=dev)
            log.info("%d tokens in %.0f s", len(neg), time.perf_counter() - t0)
            from safetensors.torch import save_file

            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = "%s.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())   # one per writer, then one rename
            try:
                save_file(self.calib.tensors(), tmp, metadata={"format": CALIBRATION_FORMAT,
                                                               "snr": str(self.calib.snr),
                                                               "texts": json.dumps(self.calib.texts)})
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        self.mu, self.cdir = self.calib.mu.to(dev), self.calib.cdir.to(dev)
        return self.calib

    # ------------------------------------------------------------------------------------------------ weights
    def _cols(self, slots) -> torch.Tensor:
        return torch.tensor([self.cfg["base_width"] + 2 * s for s in slots], dtype=torch.long)

    def _slot(self, model) -> int:
        cfg = self.cfg
        if cfg["free"]:
            return cfg["free"].pop(0)
        slot = cfg["slots"]
        tc = M.text_config(model)
        capacity = (tc.intermediate_size - cfg["base_width"]) // 2
        if slot >= capacity:                                   # widen every layer, in steps of a quarter or 64 slots
            extra = 2 * max(64, capacity // 4)
            for f in self.ffns:
                grow(f, extra)
            tc.intermediate_size = tc.intermediate_size + extra
        cfg["slots"] = slot + 1
        return slot

    @torch.no_grad()
    def write(self, rows) -> None:
        """Write the neuron pairs of these subjects (memory rows) into the learning layer: zeros when switched off."""
        rows = list(rows)
        if not rows:
            return
        mem = self.memory
        idx = torch.tensor(rows, dtype=torch.long, device=mem.device)
        on = mem.active()[idx]
        G = mem.gate_rows(rows, self.mu, self.cdir)
        V = mem.V[idx] * on[:, None]
        cd = self.cdir[None, :].expand(len(rows), -1) * on[:, None]
        _, (g, u, d) = dense_triple(self.ffn)
        dev, dt = g.weight.device, g.weight.dtype
        a = self._cols([mem.entries[i]["slot"] for i in rows]).to(dev)
        g.weight[a] = G.to(dev, dt)
        g.weight[a + 1] = (G - D * cd).to(dev, dt)
        u.weight[a] = cd.to(dev, dt)
        u.weight[a + 1] = cd.to(dev, dt)
        d.weight[:, a] = (V.T / D).to(dev, dt)
        d.weight[:, a + 1] = (-V.T / D).to(dev, dt)

    @torch.no_grad()
    def silence(self, rows) -> None:
        _, (g, u, d) = dense_triple(self.ffn)
        a = self._cols([self.memory.entries[i]["slot"] for i in rows]).to(d.weight.device)
        d.weight[:, a] = 0
        d.weight[:, a + 1] = 0

    # ------------------------------------------------------------------------------------------------ learning
    def _keys(self, model, tok, words) -> torch.Tensor:
        """Centred inputs of the learning layer at the last token of each subject: words = [(subject, wording)]."""
        prompts = [M.chat(tok, w, self.system) for _, w in words]
        pos = [M.subject_last_token(tok, p, s, w) for p, (s, w) in zip(prompts, words)]
        return M.ffn_inputs_at(model, tok, self.ffn, prompts, pos).to(self.memory.device) - self.mu

    def _fit(self, model, tok, rows) -> Dict[int, tuple]:
        mem = self.memory
        rows = list(rows)
        if not rows:
            return {}
        self.silence(rows)
        subjects = [mem.entries[i]["subject"] for i in rows]
        items = []
        for i, subj, kept in zip(rows, subjects, self._keep(model, tok, subjects)):
            ans = [(w, f["answer"], 1.0, True) for f in mem.entries[i]["facts"]
                   for w in [f["question"], "Answer briefly. " + f["question"]] + list(f.get("rephrasings", []))]
            items.append((subj, ans + kept))
        batch = 16
        trainable = [p for p in model.parameters() if p.requires_grad]   # only the value is fitted
        for p in trainable:
            p.requires_grad_(False)
        try:
            while True:
                try:
                    V, lb, la = fit_values(model, tok, self.block, self.ffn, items, steps=self.cfg["steps"],
                                           lr_rel=self.cfg["lr_rel"], cap_rel=self.cfg["cap_rel"], batch=batch,
                                           system=self.system, end_ids=self.end_ids)
                    break
                except _OOM:
                    if batch == 1:
                        raise
                    torch.cuda.empty_cache()
                    batch = max(1, batch // 2)
                    log.warning("out of GPU memory while fitting values; retrying %d at a time", batch)
        finally:
            for p in trainable:
                p.requires_grad_(True)
        for k, i in enumerate(rows):
            mem.V[i] = V[k].to(mem.device)
        return {i: (float(lb[k]), float(la[k])) for k, i in enumerate(rows)}

    def _keep(self, model, tok, subjects: List[str]) -> List[List[tuple]]:
        """Preservation rows for each subject (with preserve on): general prompts about it, and what the model says to
        them while these subjects' neurons are silent, which the fit must leave as it was. One generation for all."""
        if not self.cfg.get("preserve", False) or not subjects:
            return [[] for _ in subjects]
        prompts = [t.format(s=s) for s in subjects for t in PRESERVE]
        outs = M.generate(model, tok, [M.chat(tok, p, self.system) for p in prompts], PRESERVE_TOKENS)
        w = float(self.cfg.get("preserve_weight", PRESERVE_WEIGHT))
        rows = [(p, o.strip(), w, False) for p, o in zip(prompts, outs)]
        k = len(PRESERVE)
        return [[r for r in rows[j * k:(j + 1) * k] if r[1]] for j in range(len(subjects))]

    def _common(self, model, tok, subject: str) -> None:
        """Refuse a subject that is not a name: a function word, or a string in more than COMMON_SHARE of the text
        the neurons must stay silent on."""
        words = subject.strip().lower()
        if words in FUNCTION_WORDS:
            raise ValueError("the subject %r is a common word, not a name; set \"subject\" to the name the question "
                             "is about" % subject)
        texts = self.calibration(model, tok).lowered()
        pat = re.compile(r"(?<!\w)" + re.escape(words) + r"(?!\w)")
        share = sum(1 for t in texts if pat.search(t)) / max(1, len(texts))
        if share > COMMON_SHARE:
            raise ValueError("the subject %r appears in %.0f%% of ordinary text, so its neurons would switch on all "
                             "over it; set \"subject\" to a more specific name" % (subject, 100 * share))

    def learn(self, model, tok, item: Dict) -> Learned:
        t0 = time.perf_counter()
        q, a = str(item.get("question") or "").strip(), str(item.get("answer") or "").strip()
        if not q or not a:
            raise ValueError("an item needs a question and an answer (or a text)")
        subj = str(item.get("subject") or "").strip() or _subject_of(model, tok, q)
        reph = [str(r).strip() for r in (item.get("rephrasings") or []) if str(r).strip()]
        for w in [q] + reph:
            if subj.lower() not in w.lower():
                raise ValueError("the subject %r must appear in every wording; it is not in %r" % (subj, w))
        self._common(model, tok, subj)
        cal = self.calibration(model, tok)
        mem, mu = self.memory, self.mu
        before = mem.active().clone()
        i = mem.find(subj)
        if i is None:
            slot = self._slot(model)
            i = mem.add_entry(subj)
            mem.entries[i]["slot"] = slot
        fact = {"question": q, "answer": a, "rephrasings": reph}
        if item.get("source"):
            fact["source"] = item["source"]
        mem.entries[i]["facts"].append(fact)
        words = list(dict.fromkeys([q] + reph[:1]))
        kc = self._keys(model, tok, [(subj, w) for w in words])
        mem.T_sum[i] += kc[0]
        mem.T_cnt[i] += 1
        mem.W[i] = cal.solve((mem.T_sum[i] / mem.T_cnt[i])[None, :])[0]
        rows = mem.add_keys(i, kc)
        mem.lo[i] = (mem.own_keys(i) @ mem.W[i]).min()
        mem.hi_base[i] = cal.ceiling(mem.W[i:i + 1], [subj], mu)[0].to(mem.device)
        raised = mem.update_ceilings([i], rows)
        active = mem.active()
        losses = self._fit(model, tok, [i]) if bool(active[i]) else {}
        self.write(sorted({i} | set(raised)))
        lost = sorted(mem.entries[j]["subject"] for j in raised
                      if j < len(before) and bool(before[j]) and not bool(active[j]))
        dt = time.perf_counter() - t0
        self.seconds += dt
        self.learned += 1
        note = "" if bool(active[i]) else "switched off: cannot be told apart from %s" % self._blocker(i)
        lb, la = losses.get(i, (float("nan"), float("nan")))
        return Learned(subj, q, a, bool(active[i]), note, lb, la, lost, dt, item.get("source"))

    def read(self, model, tok, text: str) -> List[Learned]:
        sents = sentences(text)
        if not sents:
            return []
        out = []
        for s, kept in zip(sents, quiz(model, tok, sents, self.system)):
            fs = to_facts(s, kept)
            if not fs:
                out.append(Learned("", "", "", False, "no study question passed its own check", source=s))
            for f in fs:
                try:
                    out.append(self.learn(model, tok, f))
                except ValueError as e:                   # one unusable study question; keep the others
                    out.append(Learned(str(f.get("subject") or ""), str(f.get("question") or ""),
                                       str(f.get("answer") or ""), False, str(e), source=s))
        return out

    def forget(self, model, tok, subject: str) -> bool:
        mem = self.memory
        i = mem.find(subject)
        if i is None:
            return False
        self.calibration(model, tok)
        _, (g, u, d) = dense_triple(self.ffn)
        a = self._cols([mem.entries[i]["slot"]]).to(g.weight.device)
        with torch.no_grad():
            for t in (g.weight, u.weight):
                t[a] = 0
                t[a + 1] = 0
            d.weight[:, a] = 0
            d.weight[:, a + 1] = 0
        self.cfg["free"].append(mem.entries[i]["slot"])
        mem.remove(i)
        if mem.n:
            mem.recompute_ceilings()
            active = mem.active()
            back = [j for j in range(mem.n) if bool(active[j]) and float(mem.V[j].abs().sum()) == 0.0]
            self._fit(model, tok, back)
            self.write(range(mem.n))
        return True

    def _blocker(self, i: int) -> str:
        mem = self.memory
        if mem.m:
            sc = mem.Kc[:mem.m] @ mem.W[i]
            sc[mem.key_rows[i]] = -1e30
            j = int(sc.argmax())
            if sc[j] >= mem.lo[i]:
                return mem.entries[int(mem.K_owner[j])]["subject"]
        return "ordinary text"

    def rebuild(self, model, tok) -> None:
        """After a reload: the keys and thresholds again from the facts' wordings, the values from the weights."""
        t0 = time.perf_counter()
        cal = self.calibration(model, tok)
        mem, entries = self.memory, self.cfg["subjects"]
        n = len(entries)
        words, owner, taught = [], [], []
        for i, e in enumerate(entries):
            for f in e["facts"]:
                for k, w in enumerate(dict.fromkeys([f["question"]] + list(f.get("rephrasings", []))[:1])):
                    words.append((e["subject"], w))
                    owner.append(i)
                    taught.append(k == 0)
        kc = self._keys(model, tok, words)
        mem.n, mem.m = 0, 0
        mem._ensure(max(n, 1), max(len(words), 1))
        own = torch.tensor(owner, device=mem.device)
        t = torch.tensor(taught, device=mem.device)
        mem.T_sum[:n] = torch.zeros(n, self.d, device=mem.device).index_add_(0, own[t], kc[t])
        mem.T_cnt[:n] = torch.bincount(own[t], minlength=n).float()
        mem.W[:n] = cal.solve(mem.T_sum[:n] / mem.T_cnt[:n, None].clamp(min=1))
        mem.Kc[:len(words)] = kc
        mem.K_owner[:len(words)] = own
        mem.n, mem.m = n, len(words)
        mem.on[:n] = True
        mem._reindex()
        lo = torch.full((n,), 1e30, device=mem.device)
        mem.lo[:n] = lo.scatter_reduce(0, own, (kc * mem.W[own]).sum(-1), reduce="amin")
        mem.hi_base[:n] = cal.ceiling(mem.W[:n], [e["subject"] for e in entries], self.mu).to(mem.device)
        mem.recompute_ceilings()
        _, (g, u, d) = dense_triple(self.ffn)
        a = self._cols([e["slot"] for e in entries]).to(d.weight.device)
        mem.V[:n] = (d.weight[:, a].detach().T.float() * D).to(mem.device)
        self.write(range(n))
        log.info("%d subjects ready to keep learning in %.1f s", n, time.perf_counter() - t0)


def _check(ffns, tc) -> None:
    act = str(getattr(tc, "hidden_act", getattr(tc, "hidden_activation", ""))).lower()
    width = getattr(tc, "intermediate_size", None)
    if act not in ("silu", "swish") or not isinstance(width, int):
        raise NotImplementedError("sthiti writes into gated SiLU feed-forward layers of one width (Llama, Qwen, "
                                  "Mistral and similar); this model has activation %r" % act)
    for k, f in enumerate(ffns):
        names, mods = dense_triple(f)
        if names is None or mods[0].out_features != width:
            raise NotImplementedError("sthiti writes into dense gated feed-forward layers; layer %d of this model is "
                                      "%s" % (k, type(f).__name__))


_QUESTION_WORDS = {"who", "what", "where", "when", "which", "why", "how", "whose", "whom", "in", "on", "at", "for",
                   "from", "to", "by", "with", "of", "is", "was", "are", "were", "did", "does", "do", "has", "have",
                   "had", "name", "tell", "give", "list", "the", "a", "an"}
_JOINERS = {"van", "von", "de", "der", "den", "da", "di", "du", "del", "della", "la", "le", "of", "the", "and", "y",
            "bin", "ibn", "al", "el"}


def candidate_names(question: str) -> List[str]:
    """Spans of the question that look like names: capitalised words, with joining words (van, de, of...) inside."""
    words = re.findall(r"[^\s?!,;:()\"\u201c\u201d]+", question)
    spans, cur = [], []
    for k, w in enumerate(words):
        bare = w.strip(".'\u2019")
        first = bare[:1]
        if first.isupper() and not (k == 0 and bare.lower() in _QUESTION_WORDS):
            cur.append(w)
        elif cur and (bare.lower() in _JOINERS or first.isdigit()):
            cur.append(w)
        elif cur:
            spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    out = []
    for sp in spans:
        while sp and sp[-1].strip(".'\u2019").lower() in _JOINERS:
            sp = sp[:-1]
        while sp and sp[0].strip(".'\u2019").lower() in _JOINERS:
            sp = sp[1:]
        name = re.sub(r"['\u2019]s$", "", " ".join(sp)).strip(".")
        if name and name.lower() in question.lower():
            out.append(name)
    return out


def _clean_name(text: str) -> str:
    text = text.strip().split("\n")[0]
    text = re.sub(r"^(?:name|subject|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[*_`\"\u201c\u201d\u2018]", "", text)
    return text.strip().strip("'\u2019.?!:;, ")


def _subject_of(model, tok, question: str) -> str:
    """The name the question is about: the model is asked; its reply is matched to a name in the question."""
    p = M.chat(tok, "Which name or title is this question about? Reply with only that name, exactly as written in "
               "the question.\n\nQuestion: %s" % question, system=None)
    out = _clean_name(M.generate(model, tok, [p], 24)[0])
    low = question.lower()
    cands = candidate_names(question)
    if out and out.lower() in low:
        inside = [c for c in cands if c.lower() in out.lower()]
        if inside:                                   # "the novel Salt Roads" -> "Salt Roads", one name per subject
            return max(inside, key=len)
        if not cands or any(ch.isupper() or ch.isdigit() for ch in out):
            i = low.find(out.lower())
            return question[i:i + len(out)]
    hit = [c for c in cands if out and (c.lower() in out.lower() or out.lower() in c.lower())]
    if hit or cands:
        return max(hit or cands, key=len)
    raise ValueError("could not tell what %r is about; add \"subject\" to the item" % question)


def _digest(texts) -> str:
    return hashlib.sha1("\n\0".join(texts).encode()).hexdigest()


def _fingerprint(model, layer: int) -> str:
    """A few weights the learning layer's input depends on, so a cached calibration is never used for another model."""
    emb = model.get_input_embeddings().weight
    blk = M.decoder_layers(model)[max(0, layer - 1)]
    p = next(blk.parameters())
    sample = torch.cat([emb[:4, :16].detach().flatten().float().cpu(), p.detach().flatten()[:64].float().cpu()])
    return hashlib.sha1(sample.numpy().tobytes()).hexdigest()[:16]
