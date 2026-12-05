"""The method's mechanics on tiny random models: what the neurons compute, where they fire, saving, loading,
switching models, forgetting and exporting. Learning quality needs a real model; see studies/."""

from __future__ import annotations

import pytest
import torch
from conftest import negatives, tiny

from sthiti import Calibration, Memory, Sthiti
from sthiti.memory import D
from sthiti.model import SYSTEM, chat, ffn_inputs_all, ffn_inputs_at, subject_last_token
from sthiti.selflearn import parse, sentences, to_facts

Q, A, S = "Where was Lotte Tarraen born?", "Vienna", "Lotte Tarraen"


def same(a, b):
    """Equal up to floating-point reordering: CPU matrix kernels are not bit-reproducible across runs on every
    platform, while a learned fact moves these logits by far more than this."""
    return torch.allclose(a, b, atol=1e-5, rtol=0)


def logits(s, text):
    enc = s.tok([text], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        return s.model(**enc).logits


def activation_at(s, question, subject):
    p = chat(s.tok, question, SYSTEM)
    x = ffn_inputs_at(s.model, s.tok, s.ffn, [p], [subject_last_token(s.tok, p, subject, question)])
    return s.bank.activation(x.to(s.model.device))


def test_nothing_learned_changes_nothing(tok, make):
    model = tiny(tok)
    text = chat(tok, Q, SYSTEM)
    enc = tok([text], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        base = model(**enc).logits
    s = Sthiti(model, tok, negatives=negatives(tok), verbose=False)
    assert same(logits(s, text), base)


def test_learn_fires_on_the_subject_and_nowhere_else(make):
    s = make()
    r = s.learn(Q, A, subject=S)
    assert r.written and r.loss_after < r.loss_before
    assert len(s.bank) == 1
    assert float(activation_at(s, Q, S)) > 0.95                 # fully on at the taught wording
    neg, _ = ffn_inputs_all(s.model, s.tok, s.ffn, negatives(s.tok))
    acts = s.bank.activation(neg.to(s.model.device))
    assert float(acts.max()) < 0.05                               # off on ordinary text and other questions


def test_value_moves_the_answer(make):
    s = make(steps=80)
    before = s.memory
    assert len(before) == 0
    r = s.learn(Q, A, subject=S)
    assert r.loss_after < 0.8 * r.loss_before


def test_two_facts_about_one_subject_share_its_neurons(make):
    s = make()
    s.learn(Q, A, subject=S)
    r = s.learn("Who wrote Salt Roads?", "Lotte Tarraen", subject="Salt Roads")
    r2 = s.learn("Which city is Lotte Tarraen from?", "Vienna", subject=S)
    assert r.written and r2.written
    assert len(s.memory) == 2 and len(s.facts()) == 3
    assert [f["subject"] for f in s.facts()].count(S) == 2


def test_subject_must_be_in_the_question(make):
    s = make()
    with pytest.raises(ValueError):
        s.learn("Where was she born?", "Vienna", subject=S)


def test_save_and_load_restore_exactly(make, tmp_path, tok):
    s = make()
    s.learn(Q, A, subject=S)
    path = str(tmp_path / "m.sthiti")
    s.save(path)
    text = chat(tok, Q, SYSTEM)
    want = logits(s, text)
    s2 = Sthiti.load(path, model=s.model, tokenizer=tok, verbose=False)
    s._hook.remove()                                            # one bank on the shared model at a time
    assert same(logits(s2, text), want)
    assert s2.facts()[0]["answer"] == A


def test_switching_models_learns_the_facts_again(make, tmp_path, tok):
    s = make()
    s.learn(Q, A, subject=S)
    s.learn("Who wrote Salt Roads?", "Mirela Okafor", subject="Salt Roads")
    path = str(tmp_path / "m.sthiti")
    s.save(path)
    other = tiny(tok, "qwen2", hidden=48, seed=1)
    s2 = Sthiti.load(path, model=other, tokenizer=tok, negatives=negatives(tok), verbose=False, steps=40)
    assert s2.d == 48 and s2.memory.V.shape == (2, 48)
    assert {f["subject"] for f in s2.facts()} == {S, "Salt Roads"}
    assert all(f["on"] for f in s2.facts())


def test_forget_brings_the_model_back(make, tok):
    s = make()
    text = chat(tok, Q, SYSTEM)
    base = logits(s, text)
    s.learn(Q, A, subject=S)
    assert not same(logits(s, text), base)
    assert s.forget(S)
    assert same(logits(s, text), base)
    assert not s.forget(S)


def test_export_is_the_same_model(make, tmp_path, tok):
    from transformers import AutoModelForCausalLM

    s = make()
    s.learn(Q, A, subject=S)
    s.learn("Who wrote Salt Roads?", "Mirela Okafor", subject="Salt Roads")
    text = chat(tok, Q, SYSTEM) + " vienna"
    want = logits(s, text)
    width = s.ffn.gate_proj.out_features
    out = s.export(str(tmp_path / "merged"))
    assert s.ffn.gate_proj.out_features == width                # the live model is left as it was
    m = AutoModelForCausalLM.from_pretrained(out).eval()
    enc = tok([text], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        got = m(**enc).logits
    assert m.config.intermediate_size == width + 4
    assert torch.allclose(got, want, atol=1e-4)


def test_stats_count_two_neurons_per_subject(make):
    s = make()
    s.learn(Q, A, subject=S)
    st = s.stats()
    assert st["neurons"] == 2 and st["added_parameters"] == 6 * 32
    assert st["export_added_bytes"] == 6 * 32 * 4 * 4             # four layers padded, float32


def test_identical_names_cannot_be_told_apart():
    torch.manual_seed(0)
    neg = torch.randn(500, 8)
    cal = Calibration(neg, torch.zeros(500, dtype=torch.long), ["text"])
    mem = Memory(8)
    k = torch.randn(1, 8) * 3
    for subj in ("A", "B"):
        i = mem.add_entry(subj)
        mem.W[i] = cal.keys(k)[0]
        mem.lo[i] = ((k - cal.mu) @ mem.W[i]).min()
        mem.set_keys(i, k)
    idx = torch.tensor([0, 1])
    mem.hi_base[idx] = cal.ceiling(mem.W[idx], ["A", "B"])
    mem.raise_ceilings(cal.mu, [0, 1], mem.K, mem.K_owner)
    assert not mem.active().any()


def test_bank_is_a_soft_step():
    from sthiti.memory import Bank

    cdir = torch.zeros(4)
    cdir[0] = 1.0
    gate = torch.tensor([[1.0, 0.0, 0.0, 0.0]]) * 0 + torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    value = torch.tensor([[0.0, 0.0, 6.0, 0.0]])
    bank = Bank(gate, cdir, value)
    x = torch.tensor([[1.0, z, 0.0, 0.0] for z in (-20.0, 0.0, 3.0, 30.0)])
    out = bank(x)[:, 2]
    assert abs(float(out[0])) < 1e-3 and abs(float(out[-1]) - 6.0) < 1e-3
    assert 0 < float(out[2]) < 6.0
    assert torch.allclose(bank.activation(x)[:, 0] * 6.0, out)
    assert D == 6.0


def test_parse_and_group_study_questions():
    text = ("1. Where was Lotte Tarraen born? | Vienna | Lotte Tarraen\n"
            "Which city is Lotte Tarraen from? | Vienna | Lotte Tarraen\n"
            "When was Lotte Tarraen born? | 1901 | Lotte Tarraen\n"
            "not a question | x | y\n")
    rows = parse(text)
    assert len(rows) == 3 and rows[0]["question"] == "Where was Lotte Tarraen born?"
    facts = to_facts("Lotte Tarraen was born in Vienna in 1901.", rows)
    assert [(f["answer"], len(f["rephrasings"])) for f in facts] == [("Vienna", 1), ("1901", 0)]
    assert sentences("Lotte Tarraen was born in Vienna. She wrote Salt Roads in 1930. 2 more.") == [
        "Lotte Tarraen was born in Vienna.", "She wrote Salt Roads in 1930.", "2 more."]


def test_read_learns_what_passes_its_own_check(make, monkeypatch):
    import sthiti.core as core

    def fake_quiz(model, tok, texts, system, diag=None):
        return [[{"question": Q, "answer": A, "name": S},
                 {"question": "Which city is Lotte Tarraen from?", "answer": A, "name": S}], []]

    monkeypatch.setattr(core, "quiz", fake_quiz)
    s = make()
    out = s.read("Lotte Tarraen was born in Vienna. It has been many years.")
    assert [r.written for r in out] == [True, False]
    assert out[0].source == "Lotte Tarraen was born in Vienna."
    assert s.facts()[0]["rephrasings"] == ["Which city is Lotte Tarraen from?"]


@pytest.mark.parametrize("arch", ["llama", "qwen2", "mixtral", "qwen2_moe", "lfm2", "qwen3_5"])
def test_any_feed_forward_kind(tok, arch):
    model = tiny(tok, arch)
    text = chat(tok, Q, SYSTEM)
    enc = tok([text], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        base = model(**enc).logits
    s = Sthiti(model, tok, negatives=negatives(tok), verbose=False, steps=10)
    assert same(logits(s, text), base)
    r = s.learn(Q, A, subject=S)
    assert r.loss_after < r.loss_before
    assert not same(logits(s, text), base)


def test_command_line_help():
    from sthiti.cli import main

    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
