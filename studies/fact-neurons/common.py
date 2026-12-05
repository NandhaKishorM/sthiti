"""Shared by every arm: the model, the prompt, answers, scoring and the test sets.

Every arm is scored by exactly this code, on the same prompts, with greedy decoding. Answers are scored by string
match against the reference answers (`matches`, `score`).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
import unicodedata
from typing import Dict, List, Optional, Sequence

import torch

# Use the installed flash-linear-attention package, never kernels fetched from the Hub at load time
# (transformers 5.26 does that by default and it fails offline). Checked on the pod: fla 0.6.1 on this
# GPU matches the plain PyTorch path (logit cosine 0.9997-0.9999, same top answer on every probe prompt).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("KEDIT_DATA", os.path.join(HERE, "data"))
WORK = os.environ.get("KEDIT_WORK", os.path.join(HERE, "work"))
MODEL = os.environ.get("KEDIT_MODEL", "Qwen/Qwen3.5-4B")
SET = os.environ.get("KEDIT_SET", "facts")          # facts | long | subjective
SYSTEM = ("Answer with only the answer: a single word, name, or number. No explanation." if SET == "facts" else
          "Answer briefly and directly.")
MAX_NEW = {"facts": 16, "long": 96, "subjective": 64}[SET]


# --------------------------------------------------------------------------------------- utilities
def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Phase:
    """Wall time and peak GPU memory of one phase, measured the same way for both arms."""

    def __init__(self, name: str, record: Dict):
        self.name, self.record = name, record

    def __enter__(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.record[self.name] = {"seconds": round(time.perf_counter() - self.t0, 2),
                                  "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
        log("phase", self.name, self.record[self.name])


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def sign_test(fixed: int, broken: int) -> Dict:
    """Sthiti's rule: a change passes when it fixes clearly more than it breaks."""
    n = fixed + broken
    return {"fixed": fixed, "broken": broken,
            "passes": fixed > broken and fixed - broken >= 2 * math.sqrt(n),
            "clearly_hurts": broken > fixed and broken - fixed >= 2 * math.sqrt(n)}


# --------------------------------------------------------------------------------------- data
def read_csv(path: str) -> List[Dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def facts() -> List[Dict]:
    """The rows with all three wordings. For the short facts the held-out wordings live in their own
    file, read for scoring only; long and subjective rows carry them in one file."""
    if SET != "facts":
        rows = read_csv(os.path.join(DATA, SET + ".csv"))
        n = int(os.environ.get("KEDIT_N", "0"))
        return rows[:n] if n else rows
    rows = read_csv(os.path.join(DATA, os.environ.get("KEDIT_FACTS", "facts_popqa.csv")))
    wpath = os.path.join(DATA, os.environ.get("KEDIT_WORDINGS", "wordings_popqa.csv"))
    extra = {r["id"]: r for r in read_csv(wpath)}
    for r in rows:
        r.update({k: extra[r["id"]][k] for k in ("check_question", "test_question")})
    n = int(os.environ.get("KEDIT_N", "0"))
    return rows[:n] if n else rows


def pools() -> Dict[str, List[Dict]]:
    """Real facts the model may already know, for the forgetting side of the check and the test.

    pools_popqa*.json (popqa_build.py): PopQA facts the model answers right (same relations as the new facts) and
    CounterFact facts (other relations), each split into a check half and a test half with no subject in both.
    pools.json: the CounterFact pools alone (KEDIT_POOLS=pools.json).
    """
    with open(os.path.join(DATA, os.environ.get("KEDIT_POOLS", "pools_popqa.json"))) as f:
        return json.load(f)


def protect_items() -> List[Dict]:
    """3,000 real names in their own CounterFact sentences, none in any check or test set."""
    with open(os.path.join(DATA, "protect.json")) as f:
        return json.load(f)


# --------------------------------------------------------------------------------------- model
def load_model(path: str = MODEL, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map="cuda")
    model.eval()
    model.requires_grad_(False)
    return model, tok


def decoder_layers(model) -> torch.nn.ModuleList:
    """The text decoder's layer list, whichever wrapper the checkpoint loads into."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers") and "visual" not in name \
                and "vision" not in name and len(mod) > 8:
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    assert best is not None, "no decoder layers found"
    return best[1]


def chat(tok, question: str, system: Optional[str] = SYSTEM) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def generate(model, tok, questions: Sequence[str], batch: int = 96, max_new: int = MAX_NEW,
             on_batch=None) -> List[str]:
    """Greedy answers in the same chat format every arm is scored in (first line only for short
    facts). `on_batch(enc)`, if given, runs before each batch is generated (it can read the padding mask)."""
    tok.padding_side = "left"
    out: List[str] = []
    order = sorted(range(len(questions)), key=lambda i: len(questions[i]))
    res: Dict[int, str] = {}
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([chat(tok, questions[i]) for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        if on_batch is not None:
            on_batch(enc)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(row, skip_special_tokens=True).strip()
            res[i] = text.split("\n")[0].strip() if SET == "facts" else " ".join(text.split())
    for i in range(len(questions)):
        out.append(res[i])
    return out


# --------------------------------------------------------------------------------------- scoring
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def matches(answer: str, refs: Sequence[str]) -> bool:
    """The reference appears in the answer as whole words (case, accents and punctuation ignored)."""
    a = " %s " % norm(answer)
    return any(norm(r) and (" %s " % norm(r)) in a for r in refs)


def _stem(w: str) -> str:
    """Singular and plural count as the same word (pharmaceutical / pharmaceuticals, medicine / medicines)."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def detail_found(answer: str, detail: str) -> bool:
    """A detail of a long answer is present: as a phrase, or 70% of its content words are (singular and
    plural count as the same word). Applied the same way to every arm."""
    if matches(answer, [detail]):
        return True
    words = [_stem(w) for w in norm(detail).split() if len(w) > 3]
    if not words:
        return False
    a = {_stem(w) for w in norm(answer).split()}
    return sum(w in a for w in words) / len(words) >= 0.7


def score(answer: str, item: Dict):
    """(all details right, share of details right). A short fact has one detail: the answer."""
    if "details" in item:
        found = [detail_found(answer, d) for d in item["details"]]
        return all(found), sum(found) / len(found)
    ok = matches(answer, item["refs"])
    return ok, float(ok)


# --------------------------------------------------------------------------------------- test sets
def item_sets(fs: List[Dict], pl: Dict[str, List[Dict]], which: str) -> Dict[str, List[Dict]]:
    """which = 'check' or 'test'. Each item: id, question, refs (accepted answers)."""
    word = {"check": "check_question", "test": "test_question"}[which]

    def item(f, q):
        it = {"id": f["id"], "question": f[q], "refs": json.loads(f["refs"]) if f.get("refs") else [f["answer"]]}
        if f.get("details"):
            it["details"] = f["details"].split("|")
        return it

    sets = {"facts_" + which: [item(f, word) for f in fs],
            "same_rel_" + which: pl["same_rel_" + which],
            "other_rel_" + which: pl["other_rel_" + which]}
    if which == "test":
        sets["facts_learned"] = [item(f, "question") for f in fs]
    return sets


def answer_sets(model, tok, sets: Dict[str, List[Dict]], on_batch=None) -> Dict[str, List[Dict]]:
    """Answers every item and scores it by string match: the reference as whole words for a short answer, and
    for a long answer every detail (`score`)."""
    out = {}
    for name, items in sets.items():
        mx = MAX_NEW if name.startswith("facts") else 16
        ans = generate(model, tok, [it["question"] for it in items], max_new=mx, on_batch=on_batch)
        rows = []
        for it, a in zip(items, ans):
            ok, rec = score(a, it)
            rows.append({"id": it["id"], "answer": a, "match": ok, "recall": round(rec, 3)})
        out[name] = rows
    return out


def summarize(scored: Dict[str, List[Dict]], base: Optional[Dict[str, List[Dict]]] = None) -> Dict:
    """Accuracy per set. For real-fact sets, also how many of the facts the original model got right are
    still right ('kept')."""
    s = {}
    for name, rows in scored.items():
        d = {"n": len(rows),
             "match": round(sum(r["match"] for r in rows) / max(1, len(rows)), 4),
             "detail_recall": round(sum(r.get("recall", float(r["match"])) for r in rows) / max(1, len(rows)), 4)}
        if base is not None and name in base and not name.startswith("facts"):
            for key in ("match",):
                was = [i for i, r in enumerate(base[name]) if r[key]]
                d["kept_" + key] = round(sum(rows[i][key] for i in was) / max(1, len(was)), 4)
                d["was_right_" + key] = len(was)
        s[name] = d
    return s


def fixed_broken(before: Dict[str, List[Dict]], after: Dict[str, List[Dict]], key: str = "match",
                 only: Optional[Sequence[str]] = None) -> Dict:
    f = b = 0
    for name in before:
        if only is not None and name not in only:
            continue
        for x, y in zip(before[name], after[name]):
            f += (not x[key]) and y[key]
            b += x[key] and (not y[key])
    return sign_test(f, b)


def check_verdict(before: Dict, after: Dict, key: str = "match") -> Dict:
    """The whole check set must be fixed clearly more than broken, and the real-fact part on its own
    must not be clearly hurt."""
    allv = fixed_broken(before, after, key)
    real = fixed_broken(before, after, key, only=[n for n in before if not n.startswith("facts")])
    return {"all": allv, "real_facts": real, "kept": allv["passes"] and not real["clearly_hurts"]}


# --------------------------------------------------------------------------------------- general ability
_WIKI_CACHE: Dict[str, torch.Tensor] = {}


@torch.no_grad()
def wikitext_ppl(model, tok, n_docs: int = 200, max_len: int = 256) -> float:
    """Perplexity on 200 fixed WikiText-103 test paragraphs (never used by either arm)."""
    if "ids" not in _WIKI_CACHE:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        paras = [t.strip() for t in ds["text"] if len(t.strip()) > 400 and not t.strip().startswith("=")]
        paras = paras[:n_docs]
        enc = tok(paras, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len)
        _WIKI_CACHE["ids"], _WIKI_CACHE["mask"] = enc["input_ids"], enc["attention_mask"]
    ids, mask = _WIKI_CACHE["ids"], _WIKI_CACHE["mask"]
    tot, cnt = 0.0, 0
    for s in range(0, len(ids), 25):
        x, m = ids[s:s + 25].to(model.device), mask[s:s + 25].to(model.device)
        lp = torch.log_softmax(model(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1)
        nll = -lp.gather(-1, x[:, 1:, None]).squeeze(-1)
        mm = m[:, 1:].float()
        tot += float((nll * mm).sum())
        cnt += float(mm.sum())
    return round(math.exp(tot / cnt), 4)


_MMLU: List[Dict] = []


@torch.no_grad()
def mmlu(model, tok, n: int = 400) -> float:
    """400 fixed MMLU questions, answered by the letter with the highest probability."""
    if not _MMLU:
        import random

        from datasets import load_dataset
        ds = load_dataset("cais/mmlu", "all", split="test")
        idx = random.Random(0).sample(range(len(ds)), n)
        for i in idx:
            r = ds[i]
            q = r["question"] + "\n" + "\n".join("%s. %s" % (L, c) for L, c in zip("ABCD", r["choices"]))
            _MMLU.append({"q": q + "\nAnswer with the letter only.", "y": int(r["answer"])})
    letters = [tok.encode(L, add_special_tokens=False)[0] for L in "ABCD"]
    tok.padding_side = "left"
    right = 0
    for s in range(0, len(_MMLU), 50):
        chunk = _MMLU[s:s + 50]
        enc = tok([chat(tok, c["q"], system=None) for c in chunk], return_tensors="pt", padding=True).to(model.device)
        lg = model(**enc).logits[:, -1, letters]
        right += sum(int(p == c["y"]) for p, c in zip(lg.argmax(-1).tolist(), chunk))
    return round(right / len(_MMLU), 4)


def general(model, tok) -> Dict:
    return {"wikitext_ppl": wikitext_ppl(model, tok), "mmlu": mmlu(model, tok)}


def env_info() -> Dict:
    import transformers
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
            "python": sys.version.split()[0], "model": MODEL}
    try:
        import peft
        info["peft"] = peft.__version__
    except Exception:
        pass
    try:
        import fla
        info["fla"] = getattr(fla, "__version__", "?")
    except Exception:
        info["fla"] = None
    return info
