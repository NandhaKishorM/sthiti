"""`sthiti.learn` on tiny random models: one question and answer at a time, written into the weights, saved and
loaded with plain transformers. Learning quality needs a real model; see studies/."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F
from conftest import negatives, tiny

import sthiti
from sthiti.memory import D
from sthiti.model import chat, ffn_inputs_at, subject_last_token
from sthiti.selflearn import parse, sentences, to_facts

Q, A, S = "Where was Lotte Tarraen born?", "Vienna", "Lotte Tarraen"
ITEM = {"question": Q, "answer": A, "subject": S}


def same(a, b, tol=1e-5):
    return torch.allclose(a, b, atol=tol, rtol=0)


def logits(model, tok, text):
    enc = tok([text], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        return model(**enc).logits


def pair_activation(model, tok, x):
    """How far the first stored subject's two neurons are switched on, from the weights alone."""
    cfg = model.config.sthiti
    ffn = sthiti.core._STATES[model].ffn
    a = cfg["base_width"] + 2 * cfg["subjects"][0]["slot"]
    g, u = ffn.gate_proj.weight[a:a + 2].float(), ffn.up_proj.weight[a:a + 2].float()
    h = F.silu(x @ g.T) * (x @ u.T)
    return (h[..., 0] - h[..., 1]) / D


def test_learning_writes_into_the_weights_and_transformers_loads_it(tok, opts, tmp_path):
    from transformers import AutoModelForCausalLM

    model = tiny(tok)
    width = model.config.intermediate_size
    r = sthiti.learn(model, tok, ITEM, **opts)[0]
    assert r.written and r.loss_after < r.loss_before
    assert model.config.intermediate_size == width + 128
    assert model.model.layers[3].mlp.up_proj.out_features == width + 128
    text = chat(tok, Q, None)
    want = logits(model, tok, text)
    model.save_pretrained(tmp_path / "m")
    back = AutoModelForCausalLM.from_pretrained(tmp_path / "m").eval()
    assert same(logits(back, tok, text), want)
    assert sthiti.facts(back) == [{"subject": S, "question": Q, "answer": A, "rephrasings": []}]


def test_the_pair_fires_on_the_subject_and_nowhere_else(tok, opts):
    model = tiny(tok)
    sthiti.learn(model, tok, ITEM, **opts)
    ffn = sthiti.core._STATES[model].ffn
    p = chat(tok, Q, None)
    x = ffn_inputs_at(model, tok, ffn, [p], [subject_last_token(tok, p, S, Q)])
    assert float(pair_activation(model, tok, x)) > 0.95
    from sthiti.model import ffn_inputs_all

    neg, _ = ffn_inputs_all(model, tok, ffn, negatives(tok))
    assert float(pair_activation(model, tok, neg).max()) < 0.05


def test_unrelated_prompts_move_far_less_than_the_subject(tok, opts):
    model = tiny(tok)
    other, mine = chat(tok, "Who wrote Kestrel Bay?", None), chat(tok, Q, None)
    base_other, base_mine = logits(model, tok, other), logits(model, tok, mine)
    sthiti.learn(model, tok, ITEM, **opts)
    moved_other = float((logits(model, tok, other) - base_other).abs().max())
    moved_mine = float((logits(model, tok, mine) - base_mine).abs().max())
    print("moved: other %.2e, subject %.2e" % (moved_other, moved_mine))
    assert moved_other < 0.05 * moved_mine


def test_the_value_moves_the_answer(tok, opts):
    model = tiny(tok)
    r = sthiti.learn(model, tok, ITEM, **{**opts, "steps": 80})[0]
    assert r.loss_after < 0.8 * r.loss_before


def test_items_can_be_json_and_need_an_answer_and_a_subject_in_the_question(tok, opts):
    model = tiny(tok)
    assert sthiti.learn(model, tok, json.dumps(ITEM), **opts)[0].written
    with pytest.raises(ValueError):
        sthiti.learn(model, tok, {"question": Q, "answer": ""})
    with pytest.raises(ValueError):
        sthiti.learn(model, tok, {"question": "Where was she born?", "answer": A, "subject": S})


def test_two_facts_about_one_subject_share_its_neurons(tok, opts):
    model = tiny(tok)
    sthiti.learn(model, tok, ITEM, **opts)
    sthiti.learn(model, tok, {"question": "Which city is Lotte Tarraen from?", "answer": A, "subject": S})
    sthiti.learn(model, tok, {"question": "Who wrote Salt Roads?", "answer": "Mirela Okafor", "subject": "Salt Roads"})
    st = sthiti.stats(model)
    assert st["subjects"] == 2 and st["facts"] == 3 and st["added_neurons_per_layer"] == 128


def test_a_reloaded_model_keeps_learning(tok, opts, tmp_path):
    from transformers import AutoModelForCausalLM

    model = tiny(tok)
    sthiti.learn(model, tok, ITEM, **opts)
    sthiti.learn(model, tok, {"question": "Who wrote Salt Roads?", "answer": "Mirela Okafor", "subject": "Salt Roads"})
    ffn = sthiti.core._STATES[model].ffn
    before = ffn.gate_proj.weight.clone()
    model.save_pretrained(tmp_path / "m")
    back = AutoModelForCausalLM.from_pretrained(tmp_path / "m").eval()
    r = sthiti.learn(back, tok, {"question": "Where was Ines Morrow born?", "answer": "Utrecht",
                                 "subject": "Ines Morrow"}, negatives=negatives(tok), cache_dir=opts["cache_dir"])[0]
    assert r.written and sthiti.stats(back)["facts"] == 3
    w0 = model.config.sthiti["base_width"]
    after = sthiti.core._STATES[back].ffn.gate_proj.weight
    drift = float((after[w0:w0 + 4] - before[w0:w0 + 4]).norm() / before[w0:w0 + 4].norm())
    assert drift < 1e-3                       # rebuilt from fresh forward passes, not refitted: equal up to rounding


def test_forgetting_brings_the_model_back(tok, opts):
    model = tiny(tok)
    text = chat(tok, Q, None)
    base = logits(model, tok, text)
    sthiti.learn(model, tok, ITEM, **opts)
    assert not same(logits(model, tok, text), base)
    assert sthiti.forget(model, tok, S) and sthiti.facts(model) == []
    assert same(logits(model, tok, text), base)
    assert not sthiti.forget(model, tok, S)
    sthiti.learn(model, tok, {"question": "Who wrote Kestrel Bay?", "answer": "Tomas Reyes", "subject": "Kestrel Bay"})
    assert model.config.sthiti["slots"] == 1                                    # the freed slot is reused


def test_switching_models_is_replaying_the_facts(tok, opts):
    one = tiny(tok)
    sthiti.learn(one, tok, ITEM, **opts)
    sthiti.learn(one, tok, {"question": "Who wrote Salt Roads?", "answer": "Mirela Okafor", "subject": "Salt Roads"})
    other = tiny(tok, "qwen2", hidden=48, seed=1)
    for f in sthiti.facts(one):
        sthiti.learn(other, tok, f, **opts)
    assert [f["question"] for f in sthiti.facts(other)] == [f["question"] for f in sthiti.facts(one)]
    assert sthiti.stats(other)["on"] == 2


def test_capacity_grows_in_steps(tok, opts):
    model = tiny(tok)
    words = "lotte tarraen mirela okafor piet van daalen ines morrow tomas reyes kestrel bay".split()
    k = 0
    for x in words:
        for y in words:
            if x != y and k < 70:
                sthiti.learn(model, tok, {"question": "Where was %s %s born?" % (x, y), "answer": "vienna",
                                          "subject": "%s %s" % (x, y)}, **{**opts, "steps": 2})
                k += 1
    assert model.config.sthiti["slots"] == 70 and sthiti.stats(model)["added_neurons_per_layer"] == 256


def test_text_items_learn_without_an_answer_key(tok, opts, monkeypatch):
    import sthiti.core as core

    def fake_quiz(model, tok, texts, system, diag=None):
        return [[{"question": Q, "answer": A, "name": S},
                 {"question": "Which city is Lotte Tarraen from?", "answer": A, "name": S}], []]

    monkeypatch.setattr(core, "quiz", fake_quiz)
    model = tiny(tok)
    out = sthiti.learn(model, tok, {"text": "Lotte Tarraen was born in Vienna. It has been many years."}, **opts)
    assert [r.written for r in out] == [True, False]
    assert out[0].source == "Lotte Tarraen was born in Vienna."
    assert sthiti.facts(model)[0]["rephrasings"] == ["Which city is Lotte Tarraen from?"]


@pytest.mark.parametrize("arch", ["llama", "qwen2", "qwen3_5"])
def test_dense_models_learn_and_reload(tok, opts, tmp_path, arch):
    from transformers import AutoModelForCausalLM

    model = tiny(tok, arch)
    text = chat(tok, Q, None)
    base = logits(model, tok, text)
    sthiti.learn(model, tok, ITEM, **{**opts, "steps": 10})
    want = logits(model, tok, text)
    assert not same(want, base)
    model.save_pretrained(tmp_path / arch)
    back = AutoModelForCausalLM.from_pretrained(tmp_path / arch).eval()
    assert same(logits(back, tok, text), want)


@pytest.mark.parametrize("arch", ["mixtral", "qwen2_moe", "lfm2"])
def test_other_feed_forward_kinds_are_refused_clearly(tok, opts, arch):
    with pytest.raises(NotImplementedError):
        sthiti.learn(tiny(tok, arch), tok, ITEM, **opts)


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
    assert sentences("Lotte Tarraen was born in St. Louis. J. R. R. Tolkien wrote it. Dr. Okafor agreed.") == [
        "Lotte Tarraen was born in St. Louis.", "J. R. R. Tolkien wrote it.", "Dr. Okafor agreed."]


def test_command_line_learns_json_lines_and_resumes(tok, tmp_path, monkeypatch):
    import sthiti.cli as cli
    import sthiti.fit as fit

    src = tmp_path / "base"
    tiny(tok).save_pretrained(src)
    tok.save_pretrained(src)
    monkeypatch.setattr(fit, "default_texts", lambda t, system, **k: negatives(t))
    monkeypatch.setattr(sthiti.core, "default_texts", lambda t, system, **k: negatives(t))
    monkeypatch.setenv("STHITI_CACHE", str(tmp_path / "cache"))
    rows = [ITEM, {"question": "Who wrote Salt Roads?", "answer": "Mirela Okafor", "subject": "Salt Roads"},
            {"question": "Where was she born?", "answer": "Utrecht", "subject": "Ines Morrow"},
            {"question": "Who wrote Kestrel Bay?", "answer": "Tomas Reyes", "subject": "Kestrel Bay"}]
    data = tmp_path / "facts.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n")
    out = str(tmp_path / "out")
    cli.main(["learn", str(src), "--out", out, "--file", str(data), "--every", "1", "--device", "cpu"])
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    cli.main(["learn", out, "--file", str(data), "--device", "cpu"])
    from transformers import AutoModelForCausalLM

    back = AutoModelForCausalLM.from_pretrained(out)
    assert back.config.sthiti["progress"] == 4
    assert [f["subject"] for f in sthiti.facts(back)] == [S, "Salt Roads", "Kestrel Bay"]


def test_command_line_help():
    from sthiti.cli import main

    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0


def test_finding_the_subject_when_an_item_has_none(tok, opts, monkeypatch):
    from sthiti.core import _subject_of, candidate_names

    assert candidate_names("Who wrote the novel Salt Roads?") == ["Salt Roads"]
    assert candidate_names("What instrument does Piet van Daalen play?") == ["Piet van Daalen"]
    assert candidate_names("In what year was the Kestrel Bay Bridge opened?") == ["Kestrel Bay Bridge"]
    assert candidate_names("What is Thomas Szasz's family name?") == ["Thomas Szasz"]
    assert candidate_names("Lotte Tarraen was born in which city?") == ["Lotte Tarraen"]
    assert candidate_names("where is it?") == []
    import sthiti.core as core

    for reply, want in [("*Salt Roads*", "Salt Roads"), ("Salt Roads.", "Salt Roads"), ("the novel", "Salt Roads"),
                        ("Name: \"Salt Roads\"", "Salt Roads"), ("Mirela Okafor", "Salt Roads")]:
        monkeypatch.setattr(core.M, "generate", lambda *a, r=reply, **k: [r])
        assert _subject_of(None, tok, "Who wrote the novel Salt Roads?") == want
    monkeypatch.setattr(core.M, "generate", lambda *a, **k: ["nothing"])
    with pytest.raises(ValueError):
        _subject_of(None, tok, "where is it?")


def test_forgetting_one_subject_leaves_the_others_as_they_were(tok, opts):
    model = tiny(tok)
    sthiti.learn(model, tok, ITEM, **opts)
    sthiti.learn(model, tok, {"question": "Who wrote Salt Roads?", "answer": "Mirela Okafor", "subject": "Salt Roads"})
    text = chat(tok, "Who wrote Salt Roads?", None)
    before = logits(model, tok, text)
    sthiti.forget(model, tok, S)
    assert same(logits(model, tok, text), before, tol=1e-3)


def test_preservation_keeps_other_answers_about_the_subject(tok, opts):
    moved = {}
    for keep in (False, True):
        model = tiny(tok)
        text = chat(tok, "Tell me about Lotte Tarraen.", None)
        base = logits(model, tok, text)
        r = sthiti.learn(model, tok, ITEM, **{**opts, "steps": 60, "preserve": keep})[0]
        assert r.written and r.loss_after < r.loss_before
        assert model.config.sthiti["preserve"] is keep
        moved[keep] = float((logits(model, tok, text)[0, -1] - base[0, -1]).abs().max())
    print("next-token logits moved on 'Tell me about': without %.3f, with %.3f" % (moved[False], moved[True]))
    assert moved[True] < moved[False]


def test_preservation_can_be_switched_on_a_model_that_already_learned(tok, opts):
    model = tiny(tok)
    sthiti.learn(model, tok, ITEM, **{**opts, "steps": 5})
    assert model.config.sthiti["preserve"] is True
    other = {"question": "What instrument does Piet van Daalen play?", "answer": "cello", "subject": "Piet van Daalen"}
    sthiti.learn(model, tok, other, preserve=False)
    assert model.config.sthiti["preserve"] is False
    sthiti.learn(model, tok, {**other, "answer": "viola"}, preserve_weight=2)
    assert model.config.sthiti["preserve"] is False and model.config.sthiti["preserve_weight"] == 2.0


def test_chat_history_puts_earlier_turns_before_the_question(tok):
    plain = chat(tok, "Tell me about Lotte Tarraen.", None)
    told = chat(tok, "Tell me about Lotte Tarraen.", None, [("Where was Lotte Tarraen born?", "Vienna")])
    assert told.endswith(plain[plain.index("Tell me about"):])
    assert told.index("Vienna") < told.index("Tell me about") and "Vienna" not in plain


def test_preservation_reference_is_the_model_knowing_the_fact(tok, opts):
    model = tiny(tok)
    sthiti.learn(model, tok, ITEM, **{**opts, "steps": 5})
    st = sthiti.core._STATES[model]
    known = [[(ITEM["question"], ITEM["answer"])]]
    with_ctx = st._keep(model, tok, ["Lotte Tarraen"], known)[0]
    st.cfg["preserve_context"] = False
    without = st._keep(model, tok, ["Lotte Tarraen"], known)[0]
    assert with_ctx and all(r[4] == tuple(known[0]) for r in with_ctx)
    assert without and all(r[4] == () for r in without)
