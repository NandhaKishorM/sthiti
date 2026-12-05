"""Everything that touches the language model: loading, the chat format, generation, finding the feed-forward
layer, and reading the feed-forward input at chosen tokens."""

from __future__ import annotations

import os
import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# Recent transformers releases fetch kernel code from the Hub when some models load (Qwen3.5's linear attention among
# them); the studies ran with this off, and so does the package unless you set it yourself.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# The system prompt every fact is learned and asked under (the one used in the studies).
SYSTEM = "Answer with only the answer: a single word, name, or number. No explanation."

FFN_NAMES = ("mlp", "feed_forward", "ffn", "block_sparse_moe")


class _Stop(Exception):
    """Raised inside a hook to end a forward pass once the layer of interest has been read."""


def pick_device(device: Optional[str] = None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model, tokenizer=None, device: Optional[str] = None, dtype=None) -> Tuple[nn.Module, object, str]:
    """A Hugging Face causal language model and its tokenizer, frozen. `model` is a name, a path or a loaded model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if isinstance(model, str):
        name = model
        device = pick_device(device)
        if dtype is None:
            dtype = torch.bfloat16
            if device == "cpu" or (device.startswith("cuda") and torch.cuda.get_device_capability()[0] < 8):
                dtype = torch.float32                          # no fast bfloat16 here (a T4, for one)
        tok = tokenizer or AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    else:
        name = name_of(model)
        if tokenizer is None:
            raise ValueError("pass the tokenizer with a loaded model")
        tok = tokenizer
    model.eval()
    model.requires_grad_(False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not getattr(tok, "is_fast", False):
        raise ValueError("a fast tokenizer is needed (it reports where each token sits in the text)")
    return model, tok, name


def name_of(model) -> str:
    """A model's name: the string itself, or the name or path it was loaded from, or its class."""
    if isinstance(model, str):
        return model
    return getattr(model.config, "_name_or_path", "") or type(model).__name__


def decoder(model) -> nn.Module:
    """The text decoder without the output head."""
    try:
        dec = model.get_decoder()
        if dec is not None and dec is not model:
            return dec
    except (AttributeError, NotImplementedError):
        pass
    return model.model


def decoder_layers(model) -> nn.ModuleList:
    """The text decoder's layer list, whichever wrapper the checkpoint loads into."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and name.endswith("layers") and "visual" not in name and "vision" not in name:
            if len(mod) >= 2 and (best is None or len(mod) > len(best)):
                best = mod
    if best is None:
        raise ValueError("no decoder layers found in %s" % type(model).__name__)
    return best


def find_ffn(layer: nn.Module) -> nn.Module:
    """The feed-forward block of one decoder layer: a dense MLP, a mixture of experts, or another kind."""
    for name in FFN_NAMES:
        mod = getattr(layer, name, None)
        if isinstance(mod, nn.Module):
            return mod
    raise ValueError("no feed-forward module in %s (looked for %s)" % (type(layer).__name__, ", ".join(FFN_NAMES)))


def default_layer(n_layers: int) -> int:
    """A fifth of the way up: layer 5 of 24 on Qwen3.5-0.8B and 6 of 32 on Qwen3.5-4B, as in the studies."""
    return max(1, min(n_layers - 2, round(0.2 * n_layers)))


def text_config(model):
    cfg = model.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def hidden_size(model) -> int:
    return int(text_config(model).hidden_size)


def chat(tok, user: str, system: Optional[str] = SYSTEM, history: Sequence[Tuple[str, str]] = ()) -> str:
    """The prompt text for one user turn, thinking off where the template supports it. `history` is earlier
    (question, answer) turns of the same conversation."""
    turns = [m for q, a in history for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
    if getattr(tok, "chat_template", None):
        msgs = ([{"role": "system", "content": system}] if system else []) + turns + [{"role": "user", "content": user}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:  # templates without a system role
            if not system:
                raise
            first = turns[0]["content"] if turns else user
            msgs = [{"role": "user", "content": system + "\n\n" + first}] + (turns[1:] + [
                {"role": "user", "content": user}] if turns else [])
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    past = "".join("Question: %s\nAnswer: %s\n\n" % (q, a) for q, a in history)
    return ("%s\n\n" % system if system else "") + past + "Question: %s\nAnswer:" % user


def turn_end(tok) -> List[int]:
    """The token(s) that close an assistant turn, appended to every answer the value is fitted on."""
    if getattr(tok, "chat_template", None):
        mark = "ANSWER0MARK"
        msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": mark}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False)
        except Exception:
            text = ""
        i = text.find(mark)
        if i >= 0:
            rest = text[i + len(mark):]
            ids = tok(rest, add_special_tokens=False)["input_ids"]
            special = set(getattr(tok, "all_special_ids", []))
            if ids and ids[0] in special:
                return [ids[0]]
    if tok.eos_token_id is not None:
        return [tok.eos_token_id]
    return []


def subject_last_token(tok, text: str, subject: str, question: str) -> int:
    """Index of the last token of the subject's name inside the formatted prompt (inside the question part)."""
    q0 = text.rfind(question)
    if q0 < 0:
        q0 = 0
    m = re.search(re.escape(subject), text[q0:], flags=re.IGNORECASE)
    if m is None:
        raise ValueError("the subject %r does not appear in %r" % (subject, question))
    end = q0 + m.end()
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    idx = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < end and e > q0 + m.start()]
    if not idx:
        raise ValueError("no token covers the subject %r" % subject)
    return idx[-1]


@torch.no_grad()
def generate(model, tok, prompts: Sequence[str], max_new: int = 32, batch: int = 16) -> List[str]:
    """Greedy continuations of already formatted prompts."""
    side = tok.padding_side
    tok.padding_side = "left"
    res: Dict[int, str] = {}
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    try:
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to(model.device)
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
                res[i] = tok.decode(row, skip_special_tokens=True)
    finally:
        tok.padding_side = side
    return [res[i] for i in range(len(prompts))]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def matches(answer: str, refs: Sequence[str]) -> bool:
    """The reference appears in the answer as whole words (case, accents and punctuation ignored)."""
    a = " %s " % norm(answer)
    return any(norm(r) and (" %s " % norm(r)) in a for r in refs)


def _first_tensor(args, kwargs) -> torch.Tensor:
    if args and torch.is_tensor(args[0]):
        return args[0]
    for k in ("hidden_states", "x", "input"):
        if torch.is_tensor(kwargs.get(k)):
            return kwargs[k]
    for v in kwargs.values():
        if torch.is_tensor(v):
            return v
    raise RuntimeError("cannot find the feed-forward input")


def _read(model, ffn: nn.Module, enc) -> torch.Tensor:
    """The feed-forward input of one layer for a batch, stopping the forward pass right there."""
    cap = {}

    def pre(m, args, kwargs):
        cap["x"] = _first_tensor(args, kwargs).float()
        raise _Stop

    h = ffn.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        decoder(model)(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
    except _Stop:
        pass
    finally:
        h.remove()
    return cap["x"]


@torch.no_grad()
def ffn_inputs_at(model, tok, ffn, prompts: Sequence[str], positions: Sequence[int], batch: int = 32) -> torch.Tensor:
    """The feed-forward input at one position of each prompt (positions counted in the unpadded prompt), on CPU."""
    side = tok.padding_side
    tok.padding_side = "left"
    out = []
    try:
        for s in range(0, len(prompts), batch):
            enc = tok(list(prompts[s:s + batch]), return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to(model.device)
            x = _read(model, ffn, enc)
            off = enc["input_ids"].shape[1] - enc["attention_mask"].sum(1)
            pos = torch.tensor(list(positions[s:s + batch]), device=x.device) + off
            out.append(x[torch.arange(len(pos), device=x.device), pos].cpu())
    finally:
        tok.padding_side = side
    return torch.cat(out) if out else torch.zeros(0, hidden_size(model))


@torch.no_grad()
def ffn_inputs_all(model, tok, ffn, texts: Sequence[str], batch: int = 16, per_batch: int = 3000,
                   max_len: int = 256, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """The feed-forward input at every token of each text but the first (at most `per_batch` random tokens per
    batch of texts), on CPU, with the index of the text each row came from."""
    side = tok.padding_side
    tok.padding_side = "right"
    gen = torch.Generator().manual_seed(seed)
    xs, tids = [], []
    try:
        for s in range(0, len(texts), batch):
            enc = tok(list(texts[s:s + batch]), return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len, add_special_tokens=False).to(model.device)
            x = _read(model, ffn, enc)
            m = enc["attention_mask"].bool().cpu()
            m[:, 0] = False
            idx = m.nonzero()
            if idx.shape[0] > per_batch:
                idx = idx[torch.randperm(idx.shape[0], generator=gen)[:per_batch]]
            xs.append(x.cpu()[idx[:, 0], idx[:, 1]])
            tids.append(idx[:, 0] + s)
    finally:
        tok.padding_side = side
    return torch.cat(xs), torch.cat(tids)
