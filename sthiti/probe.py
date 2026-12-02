"""A closed-form linear probe: regularised discriminant analysis in a whitened principal subspace.

Sthiti reads a language model's hidden states with probes of this kind. Fitting one is a few sums and one matrix
inverse, so a probe over tens of thousands of states takes seconds on a CPU and no gradient step. With two classes
its log-odds is exactly linear in the input,

    log-odds(x) = w . x + c,

which is what lets Sthiti evaluate a probe inside the model's forward pass (see `Probe.linear`).

How a probe is fitted:

1. Each feature is standardised, and the top k principal directions are found on at most 4,000 rows. k is about
   4 * sqrt(n) for n examples, at most 1,024: more directions than the examples can support would memorise them.
2. The rows are projected onto those directions and each direction is scaled to unit variance.
3. Each class gets its mean; the within-class covariance, pooled over classes, is shrunk 30% toward a multiple of
   the identity.
4. A class scores - (z - m_k)' S^-1 (z - m_k) / 2 + log prior_k, which is linear in z because S is shared.
5. Scores are divided by one temperature, chosen on three held-out folds by likelihood. A sliver of each held-out
   example (1 / (m + 2) for m examples) counts as if the runner-up had been right, so held-out answers that are all
   right cool the probe instead of leaving it at certainty.
"""

from __future__ import annotations

import numpy as np


def resolution(n: int, d: int, cap: int = 1024) -> int:
    """How many principal directions n examples of dimension d can support."""
    return int(max(2, min(n - 1, d, cap, round(4 * np.sqrt(n)))))


def principal_directions(Z: np.ndarray, k: int, seed: int = 0):
    """The top k principal directions of the centred rows Z, and their standard deviations.

    A randomised range finder with two power iterations: exact enough here, and it does not pay for a full
    decomposition of a wide matrix."""
    n, d = Z.shape
    if n <= 400 or k >= min(n, d) - 1:
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        return Vt[:k].T, S[:k] / np.sqrt(max(n - 1, 1))
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(Z @ rng.standard_normal((d, min(k + 32, min(n, d)))).astype(np.float32))
    for _ in range(2):
        Q, _ = np.linalg.qr(Z @ (Z.T @ Q))
    _, S, Vt = np.linalg.svd(Q.T @ Z, full_matrices=False)
    return Vt[:k].T, S[:k] / np.sqrt(max(n - 1, 1))


class Probe:
    """A closed-form linear classifier over hidden states (classes are integers 0 .. n_classes - 1)."""

    BASIS_ROWS = 4000
    TEMPERATURES = tuple(float(t) for t in np.geomspace(1.0, 256.0, 25))

    def __init__(self, cap: int = 1024, shrink: float = 0.3, temperature: float | None = None):
        self.cap, self.shrink, self.temperature = cap, shrink, temperature

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        self._fit(X, y)
        self.T = float(self.temperature) if self.temperature else self._held_out_temperature(X, y)
        return self

    def _fit(self, X, y):
        n = len(y)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        if n > self.BASIS_ROWS:  # a fixed subsample: the same data always gives the same probe
            pick = np.sort(np.random.default_rng(0).choice(n, self.BASIS_ROWS, replace=False))
            Zb = (X[pick] - self.mu) / self.sd
        else:
            Zb = (X - self.mu) / self.sd
        k = resolution(n, X.shape[1], self.cap)
        self.P, s = principal_directions(Zb, min(k, len(Zb) - 1))
        self.s = s.astype(np.float32) + 1e-6
        k = self.P.shape[1]
        Z = self.project(X).astype(np.float64)
        present = sorted(set(y.tolist()))
        counts = np.array([(y == c).sum() for c in present], dtype=np.float64)
        means = np.stack([Z[y == c].mean(0) for c in present])
        within = Z.T @ Z - (means * counts[:, None]).T @ means
        within = within / (n - len(present)) if n > len(present) else np.eye(k)
        within = (1 - self.shrink) * within + self.shrink * (np.trace(within) / k) * np.eye(k)
        M = np.linalg.inv(within)
        self.A = (means @ M).astype(np.float32)
        self.b = (-0.5 * np.einsum("ij,jk,ik->i", means, M, means) + np.log(counts / counts.sum())).astype(np.float32)
        self.present = present  # a class with no example yet gets no score

    def _held_out_temperature(self, X, y):
        n = len(y)
        if n < 12:
            return 4.0
        fold = np.random.default_rng(0).permutation(n) % 3
        scores, gold = [], []
        for f in range(3):
            tr, te = fold != f, fold == f
            if len(set(y[tr].tolist())) < 2:
                continue
            p = Probe(self.cap, self.shrink, temperature=1.0)
            p._fit(X[tr], y[tr])
            col = {c: j for j, c in enumerate(p.present)}
            seen = np.array([c in col for c in y[te]])
            if not seen.any():
                continue
            S = (p.project(X[te][seen]) @ p.A.T + p.b).astype(np.float64)
            scores.append(S - S.max(1, keepdims=True))
            gold.append(np.array([col[c] for c in y[te][seen]]))
        if not scores:
            return 4.0
        m = sum(len(g) for g in gold)
        doubt = 1.0 / (m + 2)
        runner = []
        for S, g in zip(scores, gold):
            R = S.copy()
            R[np.arange(len(g)), g] = -np.inf
            runner.append(R.argmax(1))
        best, best_t = None, 4.0
        for t in self.TEMPERATURES:
            nll = 0.0
            for S, g, r in zip(scores, gold, runner):
                Z = S / t
                logz = np.log(np.exp(Z).sum(1))
                rows = np.arange(len(g))
                nll += float(((1 - doubt) * (logz - Z[rows, g]) + doubt * (logz - Z[rows, r])).sum())
            if best is None or nll < best:
                best, best_t = nll, t
        return best_t

    def project(self, X):
        return (((np.asarray(X, dtype=np.float32) - self.mu) / self.sd) @ self.P) / self.s

    def scores(self, X):
        """Tempered class scores, one column per class in `present`."""
        return (self.project(X) @ self.A.T + self.b).astype(np.float64) / self.T

    def logodds(self, X):
        """For two classes: how much more the rows look like class 1 than class 0."""
        S = (self.project(X) @ self.A.T + self.b).astype(np.float64)
        col = {c: j for j, c in enumerate(self.present)}
        return (S[:, col[1]] - S[:, col[0]]) / self.T

    def linear(self):
        """For two classes: (w, c) with logodds(x) = w . x + c, in the raw feature space."""
        col = {c: j for j, c in enumerate(self.present)}
        a = (self.A[col[1]] - self.A[col[0]]).astype(np.float64) / self.s
        w = (self.P.astype(np.float64) @ a) / self.sd
        c = float(self.b[col[1]] - self.b[col[0]]) - float(self.mu.astype(np.float64) @ w)
        return w / self.T, c / self.T
