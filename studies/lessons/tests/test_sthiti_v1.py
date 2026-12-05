"""Fast checks that need no language model: the probe, the judge, the check, and the lesson rule.

    python -m pytest -q tests
"""

import numpy as np
import torch
from sthiti_v1 import OptionJudge, Probe, sign_test
from sthiti_v1.lessons import Lessons


def _two_class(n=1200, d=64, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    v = rng.standard_normal(d).astype(np.float32)
    y = ((X @ v + 0.5 * rng.standard_normal(n)) > 0).astype(int)
    return X, y, rng


def test_probe_logodds_is_linear():
    X, y, rng = _two_class()
    p = Probe().fit(X, y)
    w, c = p.linear()
    Xt = rng.standard_normal((200, X.shape[1])).astype(np.float32)
    assert np.abs(Xt.astype(np.float64) @ w + c - p.logodds(Xt)).max() < 1e-4


def test_probe_learns_a_separable_rule():
    X, y, _ = _two_class()
    p = Probe().fit(X[:900], y[:900])
    assert ((p.logodds(X[900:]) > 0).astype(int) == y[900:]).mean() > 0.85


def test_probe_resolution_grows_with_data():
    X, y, _ = _two_class(n=400, d=128)
    assert Probe().fit(X, y).P.shape[1] == 80  # 4 * sqrt(400)


def _options(nq=400, k=4, d=48, signal=0.6, seed=1):
    rng = np.random.default_rng(seed)
    q, j = np.repeat(np.arange(nq), k), np.tile(np.arange(k), nq)
    gold = rng.integers(0, k, nq)
    v = rng.standard_normal(d).astype(np.float32)
    X = rng.standard_normal((nq * k, d)).astype(np.float32) + signal * np.outer((j == gold[q]).astype(np.float32), v)
    PE, OFF = np.zeros((nq, 26), np.float32), np.zeros((nq, 26), bool)
    OFF[:, :k] = True
    logits = rng.standard_normal((nq, k)) * 1.2
    logits[np.arange(nq), gold] += 0.5
    P = np.exp(logits)
    PE[:, :k] = P / P.sum(1, keepdims=True)
    return X, q, j, gold, PE, OFF


def test_judge_is_trusted_only_when_it_knows_more_than_the_model():
    assert OptionJudge().fit(*_options(signal=0.8)).usable
    assert not OptionJudge().fit(*_options(signal=0.0)).usable


def test_judge_corrects_rather_than_replaces():
    X, q, j, gold, PE, OFF = _options(signal=0.8)
    judge = OptionJudge().fit(X, q, j, gold, PE, OFF)
    Q = judge.apply(X, q, j, PE, OFF)
    assert np.allclose(Q.sum(1), 1.0) and (Q[:, 4:] == 0).all()  # only offered options get mass
    assert (Q.argmax(1) == gold).mean() > (PE.argmax(1) == gold).mean()


def test_sign_test():
    assert sign_test(174, 68) and sign_test(105, 70) and sign_test(79, 51)
    assert not sign_test(24, 14) and not sign_test(76, 78) and not sign_test(3, 0)


def test_lesson_pushes_only_the_missing_part():
    d = 8
    w = torch.randn(d)
    it = {"w": w, "c": 0.3, "wp": w.clone(), "cp": 0.3, "d": torch.randn(d), "g": 1.0}
    h = torch.randn(5, d)
    # the learner and the model's own pick agree everywhere: nothing is missing, so nothing moves
    assert torch.allclose(Lessons.signal(it, h), torch.zeros(5))
    it2 = dict(it, wp=torch.zeros(d), cp=-50.0)  # the model would pick none of them
    assert (Lessons.signal(it2, h) > 0.99).all()
    it3 = dict(it2, wf=torch.zeros(d), cf=-50.0)  # outside the subject: the lesson fades out
    assert Lessons.signal(it3, h).abs().max() < 1e-6
