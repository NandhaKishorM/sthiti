"""The fact memory: one key, one threshold and one value per subject, and the two neurons they become.

For a subject with key direction w, threshold tau and value V, the feed-forward layer gains two neurons:

    z  = beta * (w . (x - mu) - tau)          the subject's score against its threshold
    u  = cdir . x                             about 1 on every token (stands in for the missing bias)
    out = (silu(z) * u - silu(z - D * u) * u) * V / D

so the pair adds about V where the score is well above the threshold and about nothing elsewhere. As weights:
gate rows g and g - D*cdir with g = beta * (w - (tau + w.mu) * cdir), up rows cdir and cdir, down columns V/D and
-V/D, written into the learning layer's own weights.

Everything here grows in place (buffers double when full) and updates only the rows a new fact touches, so the cost
of one more fact does not grow with copies of everything stored before it.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn

D = 6.0          # the step's width: the pair saturates at V once the score passes the threshold by D
STEEP = 24.0     # z = +-12 at the subject's lowest own score and at the highest score of anything else
QUANTILE = 0.9999
NEG_INF = -1e30


def constant_direction(X: torch.Tensor, lam: float = 1e-3):
    """The input direction that is most nearly constant over tokens, scaled so its reading is about 1."""
    X = X.float()
    cov = torch.cov(X.T)
    cov = cov + lam * float(torch.trace(cov)) / cov.shape[0] * torch.eye(cov.shape[0], device=X.device)
    c = torch.linalg.solve(cov, X.mean(0))
    p = X @ c
    return c / float(p.mean()), float(p.mean() / p.std())


class Calibration:
    """What the neurons must stay silent on: ordinary text and questions about other things, read at one layer.
    Computed once per model and layer. The solve runs on CPU (any device works); scores run on `device`."""

    def __init__(self, neg: torch.Tensor, neg_text: torch.Tensor, texts: Sequence[str], mu=None, cdir=None,
                 snr: Optional[float] = None, S_chol=None, device="cpu"):
        neg = neg.float().cpu()
        self.texts = list(texts)
        self._low = [t.lower() for t in self.texts]
        self.n = len(neg)
        if mu is None:
            cdir, snr = constant_direction(neg)
            mu = neg.mean(0)
        self.mu, self.cdir, self.snr = mu.float().cpu(), cdir.float().cpu(), float(snr)
        negc = neg - self.mu
        if S_chol is None:
            S = torch.cov(negc.T)
            S = S + 1e-2 * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0])
            S_chol = torch.linalg.cholesky(S)
        self.S_chol = S_chol.float().cpu()
        self.device = torch.device(device)
        self.negc = negc.to(self.device)
        self.neg_text = neg_text.long().to(self.device)

    def lowered(self) -> List[str]:
        """The texts, lower-cased."""
        return self._low

    def tensors(self) -> Dict[str, torch.Tensor]:
        return {"neg": (self.negc.cpu() + self.mu).contiguous(), "neg_text": self.neg_text.cpu().contiguous(),
                "mu": self.mu.contiguous(), "cdir": self.cdir.contiguous(), "S_chol": self.S_chol.contiguous()}

    def solve(self, kc: torch.Tensor) -> torch.Tensor:
        """Key directions (S + lam I)^-1 kc for centred key rows kc (on CPU, returned on kc's device)."""
        return torch.cholesky_solve(kc.float().cpu().T, self.S_chol).T.to(kc.device)

    def ceiling(self, w: torch.Tensor, subjects: Sequence[str], mu: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The 0.9999 quantile of each key's scores (x - mu) . w over the negatives, leaving out any text that names
        the subject (a fact may fire wherever its subject is named; it must stay silent everywhere else)."""
        w = w.float().to(self.device)
        shift = ((self.mu - mu.float().cpu()).to(self.device) @ w.T) if mu is not None else None
        out = torch.empty(len(subjects), device=self.device)
        chunk = max(1, (1 << 26) // max(self.n, 1))
        for s0 in range(0, len(subjects), chunk):
            scores = self.negc @ w[s0:s0 + chunk].T                 # negatives x keys
            if shift is not None:
                scores = scores + shift[None, s0:s0 + chunk]
            for j, subj in enumerate(subjects[s0:s0 + chunk]):
                low = subj.lower()
                hit = [t for t, text in enumerate(self._low) if low and low in text]
                s = scores[:, j]
                if hit:
                    s = s[~torch.isin(self.neg_text, torch.tensor(hit, device=self.device))]
                out[s0 + j] = torch.quantile(s, QUANTILE) if len(s) else NEG_INF
        return out


def _grow(t: torch.Tensor, rows: int) -> torch.Tensor:
    new = torch.zeros((rows,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
    new[:t.shape[0]] = t
    return new


class Memory:
    """Subjects with their facts, and per subject (slot i < n): key direction W, own lowest score lo, the ceiling
    of the negatives hi_base, the ceiling after every other subject's names hi, the value V, and the running sum and
    count of its taught keys. Kc holds the stored names, centred by the memory's mu, one row per wording that sets a
    threshold, each owned by a subject."""

    def __init__(self, d: int, device="cpu"):
        self.d, self.device = d, torch.device(device)
        self.n, self.m = 0, 0
        self.entries: List[Dict] = []
        self.index: Dict[str, int] = {}
        self.key_rows: List[List[int]] = []
        cap, kcap = 64, 128
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=self.device)  # noqa: E731
        self.W, self.V, self.T_sum = z(cap, d), z(cap, d), z(cap, d)
        self.T_cnt, self.lo, self.hi_base, self.hi = z(cap), z(cap), z(cap), z(cap)
        self.on = torch.ones(cap, dtype=torch.bool, device=self.device)
        self.Kc, self.K_owner = z(kcap, d), z(kcap, dt=torch.long)

    def __len__(self) -> int:
        return self.n

    @staticmethod
    def norm_subject(s: str) -> str:
        return " ".join(s.lower().split())

    def find(self, subject: str) -> Optional[int]:
        return self.index.get(self.norm_subject(subject))

    def _ensure(self, n: int, m: int) -> None:
        cap = self.W.shape[0]
        if n > cap:
            new = max(n, 2 * cap)
            for name in ("W", "V", "T_sum", "T_cnt", "lo", "hi_base", "hi"):
                setattr(self, name, _grow(getattr(self, name), new))
            on = torch.ones(new, dtype=torch.bool, device=self.device)
            on[:cap] = self.on
            self.on = on
        kcap = self.Kc.shape[0]
        if m > kcap:
            new = max(m, 2 * kcap)
            self.Kc, self.K_owner = _grow(self.Kc, new), _grow(self.K_owner, new)

    def add_entry(self, subject: str) -> int:
        self._ensure(self.n + 1, self.m)
        i = self.n
        self.entries.append({"subject": subject, "facts": []})
        self.index[self.norm_subject(subject)] = i
        self.key_rows.append([])
        for name in ("W", "V", "T_sum"):
            getattr(self, name)[i] = 0
        self.T_cnt[i] = self.lo[i] = self.hi_base[i] = self.hi[i] = 0
        self.on[i] = True
        self.n += 1
        return i

    def add_keys(self, i: int, kc: torch.Tensor) -> range:
        """Append centred key rows owned by subject i; returns their row indices."""
        k = len(kc)
        self._ensure(self.n, self.m + k)
        rows = range(self.m, self.m + k)
        self.Kc[self.m:self.m + k] = kc.to(self.device, torch.float32)
        self.K_owner[self.m:self.m + k] = i
        self.key_rows[i].extend(rows)
        self.m += k
        return rows

    def own_keys(self, i: int) -> torch.Tensor:
        return self.Kc[self.key_rows[i]]

    def update_ceilings(self, changed: Sequence[int], new_rows: Iterable[int], chunk: int = 4096) -> List[int]:
        """New names against every subject; for subjects whose key changed, every other name against them.
        Returns the subjects whose ceiling rose (besides `changed`)."""
        n, m = self.n, self.m
        changed, new_rows = list(changed), list(new_rows)
        if not n:
            return []
        if len(changed) > 64:                   # many new keys at once (a batch, or relearning): one full pass
            before = self.hi[:n].clone()
            self.recompute_ceilings()
            up = self.hi[:n] > before
            up[torch.tensor(changed, device=self.device)] = False
            return up.nonzero()[:, 0].tolist()
        for c in changed:                       # a changed key is checked against every stored name but its own
            sc = self.Kc[:m] @ self.W[c]
            sc[self.key_rows[c]] = NEG_INF
            self.hi[c] = torch.maximum(self.hi_base[c], sc.max() if m else torch.tensor(NEG_INF, device=self.device))
        top = torch.full((n,), NEG_INF, device=self.device)
        for s in range(0, len(new_rows), chunk):
            r = new_rows[s:s + chunk]
            sc = self.Kc[r] @ self.W[:n].T                          # new names x subjects
            sc[torch.arange(len(r), device=self.device), self.K_owner[r]] = NEG_INF
            top = torch.maximum(top, sc.max(0).values)
        up = top > self.hi[:n]
        if changed:
            up[torch.tensor(changed, device=self.device)] = False
        self.hi[:n] = torch.maximum(self.hi[:n], top)
        return up.nonzero()[:, 0].tolist()

    def recompute_ceilings(self) -> None:
        n, m = self.n, self.m
        chunk = max(1, min(4096, (1 << 26) // max(m, 1)))           # at most ~64M scores in memory at once
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            sc = self.Kc[:m] @ self.W[s:e].T                         # names x subjects in this chunk
            own = self.K_owner[:m]
            mask = (own[:, None] == torch.arange(s, e, device=self.device)[None, :])
            sc[mask] = NEG_INF
            top = sc.max(0).values if m else torch.full((e - s,), NEG_INF, device=self.device)
            self.hi[s:e] = torch.maximum(self.hi_base[s:e], top)

    def margin(self) -> torch.Tensor:
        return self.lo[:self.n] - self.hi[:self.n]

    def active(self) -> torch.Tensor:
        return (self.margin() > 0) & self.on[:self.n]

    def gate_rows(self, rows: Sequence[int], mu: torch.Tensor, cdir: torch.Tensor) -> torch.Tensor:
        """Gate rows g for the given subjects (zeros for those switched off; the second neuron's row is g - D*cdir)."""
        idx = torch.tensor(list(rows), dtype=torch.long, device=self.device)
        lo, hi, W = self.lo[idx], self.hi[idx], self.W[idx]
        margin = lo - hi
        ok = (margin > 0) & self.on[idx]
        beta = torch.where(ok, STEEP / margin.clamp(min=1e-12), torch.zeros_like(margin))
        tau = (lo + hi) / 2
        mu, cdir = mu.to(self.device), cdir.to(self.device)
        return beta[:, None] * (W - (tau + W @ mu)[:, None] * cdir[None, :])

    def remove(self, i: int) -> None:
        """Delete subject i; later slots move down by one."""
        keep = torch.arange(self.n, device=self.device) != i
        n = self.n - 1
        for name in ("W", "V", "T_sum", "T_cnt", "lo", "hi_base", "hi", "on"):
            t = getattr(self, name)
            t[:n] = t[:self.n][keep].clone()
        krows = torch.ones(self.m, dtype=torch.bool, device=self.device)
        krows[self.key_rows[i]] = False
        m = int(krows.sum())
        owner = self.K_owner[:self.m][krows].clone()
        self.Kc[:m] = self.Kc[:self.m][krows].clone()
        self.K_owner[:m] = owner - (owner > i).long()
        self.n, self.m = n, m
        del self.entries[i]
        self._reindex()

    def _reindex(self) -> None:
        self.index = {self.norm_subject(e["subject"]): j for j, e in enumerate(self.entries)}
        self.key_rows = [[] for _ in range(self.n)]
        for r, o in enumerate(self.K_owner[:self.m].tolist()):
            self.key_rows[o].append(r)

    def state(self) -> Dict[str, torch.Tensor]:
        n, m = self.n, self.m
        return {"W": self.W[:n], "V": self.V[:n], "T_sum": self.T_sum[:n], "T_cnt": self.T_cnt[:n],
                "lo": self.lo[:n], "hi_base": self.hi_base[:n], "hi": self.hi[:n], "on": self.on[:n].to(torch.uint8),
                "Kc": self.Kc[:m], "K_owner": self.K_owner[:m]}

    def load_state(self, t: Dict[str, torch.Tensor], entries: List[Dict]) -> None:
        n, m = len(entries), int(t["K_owner"].shape[0])
        self.n, self.m = 0, 0
        self._ensure(max(n, 1), max(m, 1))
        for name in ("W", "V", "T_sum", "T_cnt", "lo", "hi_base", "hi"):
            getattr(self, name)[:n] = t[name].to(self.device, torch.float32)
        self.on[:n] = t["on"].to(self.device).bool()
        self.Kc[:m] = t["Kc"].to(self.device, torch.float32)
        self.K_owner[:m] = t["K_owner"].to(self.device).long()
        self.n, self.m = n, m
        self.entries = entries
        self._reindex()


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
