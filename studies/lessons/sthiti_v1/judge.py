"""Judging answer options right or wrong from the model's own hidden states, and correcting its answer.

A `Probe` is fitted on the model's state just after it read each option, labelled right or wrong. "Right" means the
same thing in every question, so what it learns carries across questions. The options of one question then compete
by softmax over their log-odds, and that distribution corrects the model's own answer rather than replacing it:
among the options the question offers, the model's probability is redistributed in proportion to

    p_model ** a  *  p_judge ** b,

with (a, b) chosen by five-fold held-out accuracy (all options of a question are held out together; log-loss breaks
ties), one temperature fitted on the same held-out rows, and the correction trusted only if, held out, it fixes
clearly more of the model's mistakes than it makes (a sign test at two standard errors) without lowering balanced
accuracy. Sthiti uses this judge both as the learner it writes lessons from and as the reference for how much the
learner knows beyond the model.
"""

from __future__ import annotations

import math

import numpy as np

from .probe import Probe

#: (the model's exponent, the judge's exponent); (1, 0) would be the model alone
EXPONENTS = (
    (1.0, 0.25), (1.0, 0.5), (1.0, 1.0), (1.0, 2.0), (1.0, 3.0),
    (0.5, 0.5), (0.5, 1.0), (0.5, 2.0), (0.5, 3.0), (0.25, 2.0), (0.0, 1.0),
)  # fmt: skip
MIN_ROWS = 20


def normalise(P):
    P = np.asarray(P, np.float64)
    return P / np.clip(P.sum(1, keepdims=True), 1e-12, None)


def blend(pe, ph, offered, a, b):
    """Redistribute the model's mass over the offered options in proportion to pe**a * ph**b."""
    offered = np.broadcast_to(np.asarray(offered, bool), pe.shape)
    with np.errstate(invalid="ignore"):
        s = a * np.log(np.clip(pe, 1e-9, 1.0)) + b * np.log(np.clip(ph, 1e-9, 1.0))
        s = np.where(offered, s, -np.inf)
        s = s - s.max(1, keepdims=True)
        w = np.where(offered, np.exp(s), 0.0)
    w = w / np.clip(w.sum(1, keepdims=True), 1e-300, None)
    mass = (pe * offered).sum(1, keepdims=True)
    return np.where(offered, w * mass, pe)


def temper(Q, offered, T):
    """One temperature on the log-probabilities of the offered options."""
    Z = np.where(offered, np.log(np.clip(Q, 1e-12, 1.0)) / T, -np.inf)
    Z = Z - Z.max(1, keepdims=True)
    E = np.where(offered, np.exp(Z), 0.0)
    return E / np.clip(E.sum(1, keepdims=True), 1e-300, None)


def option_softmax(LO, offered):
    """The options of each question compete by log-odds (uniform where none was scored)."""
    Z = np.where(offered & np.isfinite(LO), LO, -np.inf)
    none = ~np.isfinite(Z).any(1)
    Z[none] = np.where(offered[none], 0.0, -np.inf)
    Z = Z - Z.max(1, keepdims=True)
    E = np.where(np.isfinite(Z), np.exp(Z), 0.0)
    return E / E.sum(1, keepdims=True)


def _balanced(gold, pred):
    by = {}
    for g, p in zip(gold, pred):
        by.setdefault(int(g), []).append(int(g) == int(p))
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else None


def sign_test(fixed: int, broken: int) -> bool:
    """Clearly more fixed than broken: the difference is at least two standard errors."""
    return fixed > broken and (fixed - broken) >= 2.0 * math.sqrt(fixed + broken)


def _correct(PEn, PJ, offered_scored, y, offered, scored):
    if scored.sum() < MIN_ROWS:
        return None, None
    idx = np.where(scored)[0]
    pe, pj, sn, gold, off = PEn[idx], PJ[idx], offered_scored[idx], y[idx], offered[idx]
    m = len(idx)
    rows = np.arange(m)

    def nll(Q):
        return float(-np.log(np.clip(Q[rows, gold], 1e-12, 1.0)).mean())

    def score(ab):
        Q = blend(pe, pj, sn, *ab)
        return float((Q.argmax(1) == gold).mean()), -nll(Q)

    a, b = max(EXPONENTS, key=score)
    Q = blend(pe, pj, sn, a, b)
    logQ = np.log(np.clip(Q, 1e-12, 1.0))
    doubt = 1.0 / (m + 2)
    R = np.where(off, logQ, -np.inf)
    R[rows, gold] = -np.inf
    runner = R.argmax(1)

    def nll_at(t):
        Z = np.where(off, logQ / t, -np.inf)
        Z = Z - Z.max(1, keepdims=True)
        lz = np.log(np.exp(Z).sum(1))
        return float(((1 - doubt) * (lz - Z[rows, gold]) + doubt * (lz - Z[rows, runner])).mean())

    T = min((0.25 * 1.08 ** i for i in range(60)), key=nll_at)
    right_q, right_m = Q.argmax(1) == gold, pe.argmax(1) == gold
    right_j = np.where(sn, pj, 0.0).argmax(1) == gold
    fixed, broken = int((right_q & ~right_m).sum()), int((right_m & ~right_q).sum())
    bal_q, bal_m = _balanced(gold, Q.argmax(1)), _balanced(gold, pe.argmax(1))
    usable = sign_test(fixed, broken) and bal_q >= bal_m
    QH = PEn.copy()
    QH[idx] = temper(Q, off, T)
    report = {"rows": m, "a": a, "b": b, "temperature": round(T, 4), "usable": bool(usable),
              "accuracy": round(float(right_q.mean()), 4), "model": round(float(right_m.mean()), 4),
              "judge_alone": round(float(right_j.mean()), 4), "balanced": round(bal_q, 4),
              "model_balanced": round(bal_m, 4), "wins": fixed, "losses": broken, "nll": round(nll_at(T), 4),
              "model_nll": round(nll(pe), 4)}
    return report, QH


class OptionJudge:
    """Each option judged right or wrong by one probe over the model's state after it read that option.

    `fit` takes option rows X (one hidden state per offered option), their question index q and option index j,
    the gold option of each question y, the model's own answer probabilities PE ([questions, L]) and the offered
    mask OFF ([questions, L])."""

    def __init__(self, L: int = 26):
        self.L = L
        self.report = self.QH = None

    def fit(self, X, q, j, y, PE, OFF, folds: int = 5):
        X = np.asarray(X, np.float32)
        q, j, y = np.asarray(q, int), np.asarray(j, int), np.asarray(y, int)
        yo = (j == y[q]).astype(int)
        self.probe = Probe().fit(X, yo)
        self.n, self.n_options = len(y), len(yo)
        nq = len(y)
        if nq < MIN_ROWS or len(set(yo.tolist())) < 2:
            return self
        fold_q = np.random.default_rng(0).permutation(nq) % folds
        fo = fold_q[q]
        LO = np.full((nq, self.L), -np.inf)
        scored = np.zeros(nq, bool)
        for f in range(folds):
            tr, te = np.where(fo != f)[0], np.where(fo == f)[0]
            if not len(te) or len(set(yo[tr].tolist())) < 2:
                continue
            p = Probe(temperature=self.probe.T).fit(X[tr], yo[tr])
            LO[q[te], j[te]] = p.logodds(X[te])
            scored[fold_q == f] = True
        self.report, self.QH = _correct(normalise(PE), option_softmax(LO, OFF), OFF.copy(), y, OFF, scored)
        return self

    @property
    def usable(self) -> bool:
        return bool(self.report and self.report["usable"])

    def apply(self, X, q, j, PE, OFF):
        """The corrected answer for new questions (q indexes their rows in PE)."""
        PEn = normalise(PE)
        if not self.usable:
            return PEn
        LO = np.full(PEn.shape, -np.inf)
        LO[np.asarray(q, int), np.asarray(j, int)] = self.probe.logodds(X)
        Q = blend(PEn, option_softmax(LO, OFF), OFF, self.report["a"], self.report["b"])
        return temper(Q, OFF, self.report["temperature"])
