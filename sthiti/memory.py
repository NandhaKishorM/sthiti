"""The fact memory: one key, one threshold and one value per subject, and the two neurons they become.

For a subject with key direction w, threshold tau and value V, the feed-forward layer gains two neurons:

    z  = beta * (w . (x - mu) - tau)          the subject's score against its threshold
    u  = cdir . x                             about 1 on every token (stands in for the missing bias)
    out = (silu(z) * u - silu(z - D * u) * u) * V / D

so the pair adds about V where the score is well above the threshold and about nothing elsewhere. As weights:
gate rows g and g - D*cdir with g = beta * (w - (tau + w.mu) * cdir), up rows cdir and cdir, down columns V/D and
-V/D. `Bank` computes exactly this beside the layer; `export` writes the same rows into the layer itself.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

D = 6.0          # the step's width: the pair saturates at V once the score passes the threshold by D
STEEP = 24.0     # z = +-12 at the subject's lowest own score and at the highest score of anything else
QUANTILE = 0.9999


def constant_direction(X: torch.Tensor, lam: float = 1e-3):
    """The input direction that is most nearly constant over tokens, scaled so its reading is about 1."""
    cov = torch.cov(X.T)
    cov = cov + lam * float(torch.trace(cov)) / cov.shape[0] * torch.eye(cov.shape[0])
    c = torch.linalg.solve(cov, X.mean(0))
    p = X @ c
    return c / float(p.mean()), float(p.mean() / p.std())


class Calibration:
    """What the neurons must stay silent on: ordinary text and questions about other things, read at one layer.
    Computed once per model and layer."""

    def __init__(self, neg: torch.Tensor, neg_text: torch.Tensor, texts: Sequence[str], mu=None, cdir=None,
                 snr: Optional[float] = None, S_chol=None):
        neg = neg.float()
        self.neg_text, self.texts = neg_text.long(), list(texts)
        self.n = len(neg)
        if mu is None:
            cdir, snr = constant_direction(neg)
            mu = neg.mean(0)
        self.mu, self.cdir, self.snr = mu.float(), cdir.float(), float(snr)
        self.negc = neg - self.mu
        if S_chol is None:
            S = torch.cov(self.negc.T)
            S = S + 1e-2 * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0])
            S_chol = torch.linalg.cholesky(S)
        self.S_chol = S_chol.float()

    def tensors(self) -> Dict[str, torch.Tensor]:
        return {"neg": (self.negc + self.mu).contiguous(), "neg_text": self.neg_text.contiguous(),
                "mu": self.mu.contiguous(), "cdir": self.cdir.contiguous(), "S_chol": self.S_chol.contiguous()}

    def keys(self, k: torch.Tensor) -> torch.Tensor:
        """Discriminant key directions (S + lam I)^-1 (k - mu), one per row of k."""
        return torch.cholesky_solve((k.float() - self.mu).T, self.S_chol).T

    def ceiling(self, w: torch.Tensor, subjects: Sequence[str], mu: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The 0.9999 quantile of each key's scores (x - mu) . w over the negatives, leaving out any text that names
        the subject (a fact may fire wherever its subject is named; it must stay silent everywhere else)."""
        out = torch.empty(len(w))
        scores = self.negc @ w.float().T                               # negatives x keys
        if mu is not None:
            scores = scores + ((self.mu - mu) @ w.float().T)[None, :]
        for i, subj in enumerate(subjects):
            low = subj.lower()
            hit = [t for t, text in enumerate(self.texts) if low and low in text.lower()]
            s = scores[:, i]
            if hit:
                s = s[~torch.isin(self.neg_text, torch.tensor(hit))]
            out[i] = torch.quantile(s, QUANTILE)
        return out


class Memory:
    """Subjects with their facts, and per subject: key direction W, own lowest score lo, the ceiling of the
    negatives hi_base, the ceiling after every other subject's names hi, and the value V. Keys K are the stored
    names (one row per wording that sets the threshold), owned by their subject."""

    def __init__(self, d: int):
        self.d = d
        self.entries: List[Dict] = []
        self.W = torch.zeros(0, d)
        self.lo = torch.zeros(0)
        self.hi_base = torch.zeros(0)
        self.hi = torch.zeros(0)
        self.V = torch.zeros(0, d)
        self.on = torch.zeros(0, dtype=torch.bool)
        self.K = torch.zeros(0, d)
        self.K_owner = torch.zeros(0, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.entries)

    @staticmethod
    def norm_subject(s: str) -> str:
        return " ".join(s.lower().split())

    def find(self, subject: str) -> Optional[int]:
        key = self.norm_subject(subject)
        for i, e in enumerate(self.entries):
            if self.norm_subject(e["subject"]) == key:
                return i
        return None

    def add_entry(self, subject: str) -> int:
        self.entries.append({"subject": subject, "facts": []})
        z = torch.zeros(1)
        self.W = torch.cat([self.W, torch.zeros(1, self.d)])
        self.lo, self.hi_base, self.hi = torch.cat([self.lo, z]), torch.cat([self.hi_base, z]), torch.cat([self.hi, z])
        self.V = torch.cat([self.V, torch.zeros(1, self.d)])
        self.on = torch.cat([self.on, torch.ones(1, dtype=torch.bool)])
        return len(self.entries) - 1

    def set_keys(self, i: int, keys: torch.Tensor) -> None:
        keep = self.K_owner != i
        self.K = torch.cat([self.K[keep], keys.float()])
        self.K_owner = torch.cat([self.K_owner[keep], torch.full((len(keys),), i, dtype=torch.long)])

    def remove(self, i: int) -> None:
        del self.entries[i]
        keep = torch.arange(len(self.W)) != i
        self.W, self.lo, self.hi_base, self.hi = self.W[keep], self.lo[keep], self.hi_base[keep], self.hi[keep]
        self.V, self.on = self.V[keep], self.on[keep]
        k = self.K_owner != i
        self.K, self.K_owner = self.K[k], self.K_owner[k]
        self.K_owner = self.K_owner - (self.K_owner > i).long()

    def raise_ceilings(self, mu: torch.Tensor, changed: Sequence[int], new_keys: torch.Tensor,
                       new_owner: torch.Tensor) -> None:
        """New names against every subject; for subjects whose key changed, every other name against them."""
        n = len(self.entries)
        if n == 0:
            return
        changed = sorted(set(changed))
        for c in changed:
            others = self.K_owner != c
            top = ((self.K[others] - mu) @ self.W[c]).max() if others.any() else torch.tensor(-1e9)
            self.hi[c] = torch.maximum(self.hi_base[c], top)
        if len(new_keys):
            sc = (new_keys.float() - mu) @ self.W.T                       # new names x subjects
            sc[new_owner[:, None] == torch.arange(n)[None, :]] = -1e9
            self.hi = torch.maximum(self.hi, sc.max(0).values)

    def recompute_ceilings(self, mu: torch.Tensor) -> None:
        n = len(self.entries)
        if n == 0:
            return
        sc = (self.K - mu) @ self.W.T
        sc[self.K_owner[:, None] == torch.arange(n)[None, :]] = -1e9
        self.hi = torch.maximum(self.hi_base, sc.max(0).values if len(self.K) else torch.full((n,), -1e9))

    def margin(self) -> torch.Tensor:
        return self.lo - self.hi

    def active(self) -> torch.Tensor:
        return (self.margin() > 0) & self.on

    def gates(self, mu: torch.Tensor, cdir: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Gate rows g of the active subjects, or of those in `mask` (the second neuron's row is g - D * cdir)."""
        a = self.active() if mask is None else mask
        tau = (self.lo[a] + self.hi[a]) / 2
        beta = STEEP / self.margin()[a]
        W = self.W[a]
        return beta[:, None] * (W - (tau + W @ mu)[:, None] * cdir[None, :])


class Bank(nn.Module):
    """The active subjects' neuron pairs, computed beside one feed-forward layer and added to its output."""

    def __init__(self, gate: torch.Tensor, cdir: torch.Tensor, value: torch.Tensor):
        super().__init__()
        self.register_buffer("gate", gate.float())
        self.register_buffer("cdir", cdir.float())
        self.register_buffer("down", (value.float() / D))

    @torch.no_grad()
    def set(self, gate: torch.Tensor, cdir: torch.Tensor, value: torch.Tensor) -> None:
        dev = self.cdir.device
        self.gate = gate.float().to(dev)
        self.cdir = cdir.float().to(dev)
        self.down = (value.float() / D).to(dev)

    def __len__(self) -> int:
        return int(self.gate.shape[0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate.device != x.device:
            self.to(x.device)
        xf = x.float()
        z = xf @ self.gate.T
        u = (xf @ self.cdir)[..., None]
        h = F.silu(z) * u - F.silu(z - D * u) * u
        return (h @ self.down).to(x.dtype)

    def activation(self, x: torch.Tensor) -> torch.Tensor:
        """How far each neuron pair is switched on at each token: 0 off, 1 fully on."""
        xf = x.float()
        z = xf @ self.gate.T
        u = (xf @ self.cdir)[..., None]
        return (F.silu(z) * u - F.silu(z - D * u) * u) / D


def _add(out, y):
    if torch.is_tensor(out):
        return out + y
    if isinstance(out, tuple):
        return (out[0] + y,) + tuple(out[1:])
    raise TypeError("unexpected feed-forward output %s" % type(out).__name__)


def attach(ffn: nn.Module, bank: Bank):
    """Add the bank's output to the feed-forward block's output. Returns the hook handle."""

    def hook(m, args, kwargs, out):
        if len(bank) == 0:
            return None
        x = args[0] if args and torch.is_tensor(args[0]) else next(v for v in kwargs.values() if torch.is_tensor(v))
        return _add(out, bank(x))

    return ffn.register_forward_hook(hook, with_kwargs=True)


GATED = (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2"))


def dense_triple(ffn: nn.Module):
    for g, u, d in GATED:
        mods = [getattr(ffn, n, None) for n in (g, u, d)]
        if all(isinstance(m, nn.Linear) for m in mods):
            return (g, u, d), mods
    return None, None


@torch.no_grad()
def grow(ffn: nn.Module, K: int) -> int:
    """Give a dense gated feed-forward layer K more neurons (all zero). Returns the first new index."""
    names, (g, u, d) = dense_triple(ffn)
    if names is None:
        raise ValueError("only dense gated feed-forward layers can be exported")
    for name, old in ((names[0], g), (names[1], u)):
        lin = nn.Linear(old.in_features, old.out_features + K, bias=old.bias is not None,
                        device=old.weight.device, dtype=old.weight.dtype)
        lin.weight.zero_()
        lin.weight[:old.out_features] = old.weight
        if old.bias is not None:
            lin.bias.zero_()
            lin.bias[:old.out_features] = old.bias
        setattr(ffn, name, lin)
    lin = nn.Linear(d.in_features + K, d.out_features, bias=d.bias is not None, device=d.weight.device,
                    dtype=d.weight.dtype)
    lin.weight.zero_()
    lin.weight[:, :d.in_features] = d.weight
    if d.bias is not None:
        lin.bias.copy_(d.bias)
    setattr(ffn, names[2], lin)
    return g.out_features
