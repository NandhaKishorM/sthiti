"""Self-learning from a single prompt: the model reads one sentence of new information, quizzes itself, checks its
own answers against the sentence, and writes what it learned into its weights. No question or answer is given.

    KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_SET=facts KEDIT_FACTS=facts_popqa_q08.csv \\
        KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json \\
        python selflearn.py --layer 5 --n 200 --out runs/selflearn_q08

For each new fact (PopQA facts the model does not know, turned into one plain sentence):
  1. read     the sentence is the only input
  2. quiz     the model writes up to 5 study questions, each with its short answer and the name it is about
  3. check    it answers each of its questions with the sentence in front of it; a question is kept only if that
              answer agrees with its own (its own reading is the only judge; no answer key is used)
  4. write    the self-edit (selfedit_facts.py): key from the name in its first question, threshold from its
              second, value fitted on all its kept questions with two prefixes
  5. test     without the sentence, the held-out PopQA test wording, which the model never wrote or saw, scored
              against PopQA's answers; plus facts it already knew, WikiText and MMLU
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selfedit import Neurons, log, save  # noqa: E402  (first: puts KEDIT_CODE on the path)

# isort: split
import common as C  # noqa: E402
import selfedit_facts as SF  # noqa: E402
from memit import subject_last_token  # noqa: E402
from selfedit_facts import all_positions, states_at  # noqa: E402

STATEMENT = {
    "occupation": "{s} works as a {o}.", "place of birth": "{s} was born in {o}.", "genre": "{s} is a work of {o}.",
    "father": "The father of {s} is {o}.", "country": "{s} is in {o}.", "producer": "{s} was produced by {o}.",
    "director": "{s} was directed by {o}.", "capital of": "{s} is the capital of {o}.",
    "screenwriter": "The screenplay of {s} was written by {o}.", "composer": "{s} was composed by {o}.",
    "religion": "The religion of {s} is {o}.", "sport": "{s} plays {o}.", "author": "{s} was written by {o}.",
    "mother": "The mother of {s} is {o}.", "capital": "The capital of {s} is {o}.",
}
QUIZ = ("Here is a piece of information:\n\"{text}\"\n\nWrite 5 different short questions that this information "
        "answers. Each question must name the thing it is about. Put each on its own line as:\n"
        "question | short answer | name of the thing the question is about\n\n"
        "Example for \"Lotte Tarraen was born in Vienna.\":\n"
        "In which city was Lotte Tarraen born? | Vienna | Lotte Tarraen\n"
        "Where was Lotte Tarraen born? | Vienna | Lotte Tarraen\n"
        "What is the birthplace of Lotte Tarraen? | Vienna | Lotte Tarraen\n"
        "Lotte Tarraen was born in which city? | Vienna | Lotte Tarraen\n"
        "Which city is Lotte Tarraen from? | Vienna | Lotte Tarraen")


def statement(f):
    s = STATEMENT[f["relation"]].format(s=f["subject"], o=f["answer"])
    return s[0].upper() + s[1:]


@torch.no_grad()
def chat_generate(model, tok, prompts, max_new, batch=32):
    tok.padding_side = "left"
    out = []
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [tok.decode(r[enc["input_ids"].shape[1]:], skip_special_tokens=True) for r in g]
    return out


def parse(text):
    rows = []
    for line in text.splitlines():
        parts = [p.strip().strip('"') for p in line.split("|")]
        if len(parts) >= 3 and parts[0].endswith("?") and parts[1] and parts[2]:
            rows.append({"question": re.sub(r"^\d+[.)]\s*", "", parts[0]), "answer": parts[1], "name": parts[2]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr_rel", type=float, default=0.1)
    ap.add_argument("--cap_rel", type=float, default=2.5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_all = time.perf_counter()
    rec = {"args": vars(args), "model": C.MODEL}
    model, tok = C.load_model()
    fs = C.facts()[:args.n]
    pl = C.pools()
    texts = [statement(f) for f in fs]

    # 2. quiz: the model writes its own study questions
    t0 = time.perf_counter()
    raw = chat_generate(model, tok, [C.chat(tok, QUIZ.format(text=t), system=None) for t in texts], 200)
    quizzes = [parse(r) for r in raw]
    # 3. check: it answers its own questions with the sentence in front of it
    flat = [(i, q) for i, qs in enumerate(quizzes) for q in qs if q["name"].lower() in q["question"].lower()]
    ctx = [C.chat(tok, "Information: %s\n\n%s" % (texts[i], q["question"])) for i, q in flat]
    read = chat_generate(model, tok, ctx, 16)
    kept = {}
    for (i, q), a in zip(flat, read):
        a = a.strip().split("\n")[0]
        if C.matches(a, [q["answer"]]) or C.matches(q["answer"], [a]):
            kept.setdefault(i, []).append(q)
    t_quiz = time.perf_counter() - t0
    learnable = []
    for i, f in enumerate(fs):
        qs = kept.get(i, [])
        if not qs:
            continue
        name = qs[0]["name"]
        qs = [q for q in qs if q["name"] == name]
        g = {"id": f["id"], "relation": f["relation"], "subject": name, "answer": qs[0]["answer"],
             "question": qs[0]["question"], "check_question": qs[1]["question"] if len(qs) > 1 else qs[0]["question"],
             "phrasings": [q["question"] for q in qs], "test_question": f["test_question"], "refs": f["refs"],
             "true_answer_extracted": C.matches(qs[0]["answer"], json.loads(f["refs"]))}
        if name.lower() in g["question"].lower() and name.lower() in g["check_question"].lower():
            learnable.append(g)
    rec["quiz"] = {"sentences": len(fs), "questions_written": sum(len(q) for q in quizzes),
                   "questions_naming_their_subject": len(flat),
                   "questions_kept_after_self_check": sum(len(v) for v in kept.values()),
                   "facts_learnable": len(learnable),
                   "extracted_answer_is_the_true_one": round(sum(g["true_answer_extracted"] for g in learnable)
                                                             / max(1, len(learnable)), 4),
                   "seconds": round(t_quiz, 1),
                   "examples": [{"text": texts[i], "quiz": raw[i][:400], "kept": kept.get(i, [])} for i in range(4)]}
    log("quiz", json.dumps({k: v for k, v in rec["quiz"].items() if k != "examples"}))

    # 4. write: the self-edit, on its own questions and answers
    L = args.layer
    n = len(learnable)
    test_items = [{"id": g["id"], "question": g["test_question"], "refs": json.loads(g["refs"])} for g in learnable]
    all_test = [{"id": f["id"], "question": f["test_question"], "refs": json.loads(f["refs"])} for f in fs]
    sets = {"facts_test": all_test, "learnable_test": test_items,
            "same_rel_test": pl["same_rel_test"], "other_rel_test": pl["other_rel_test"]}
    base = C.answer_sets(model, tok, sets)
    t1 = time.perf_counter()
    tp = [C.chat(tok, g["question"]) for g in learnable]
    cp = [C.chat(tok, g["check_question"]) for g in learnable]
    kt = states_at(model, tok, tp, [subject_last_token(tok, p, g["subject"], g["question"])
                                    for p, g in zip(tp, learnable)], L)
    kc = states_at(model, tok, cp, [subject_last_token(tok, p, g["subject"], g["check_question"])
                                    for p, g in zip(cp, learnable)], L)
    from datasets import load_dataset
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
            if len(t.split()) > 40][:200]
    known_q = [C.chat(tok, it["question"]) for k in ("same_rel_check", "other_rel_check") for it in pl[k]]
    neg = torch.cat([all_positions(model, tok, wiki, L), all_positions(model, tok, known_q, L)])
    from selfedit_any import keys_and_gates
    from selfedit_multi import D
    g2, up, ok, info = keys_and_gates(kt, kc, neg, n)
    SF.value_questions = lambda f, extra: f["phrasings"] + ["Answer briefly. " + f["question"]]
    V, _ = SF.find_values(model, tok, learnable, L, args.steps, args.lr_rel, args.cap_rel, batch=16, extra=True)
    v = V * ok[:, None]
    Neurons.grow(model, 2 * n)
    Neurons.write(model, L, g2, up, torch.cat([v, -v]).T / D)
    rec["write"] = {**info, "seconds": round(time.perf_counter() - t1, 1), "facts": n}
    log("write", rec["write"])

    # 5. test: questions it never wrote, without the sentence
    after = C.answer_sets(model, tok, sets)
    sm = C.summarize(after, base)
    rec["test"] = {"all_facts_test_wording": [sm["facts_test"]["match"], C.summarize(base)["facts_test"]["match"]],
                   "learnable_facts_test_wording": [sm["learnable_test"]["match"],
                                                    C.summarize(base)["learnable_test"]["match"]],
                   "known_kept": [sm["same_rel_test"].get("kept_match"), sm["other_rel_test"].get("kept_match")],
                   "general": C.general(model, tok)}
    rec["seconds"] = round(time.perf_counter() - t_all, 1)
    log("test", json.dumps(rec["test"]))
    save(rec, os.path.join(args.out, "results.json"))
    print("SELFLEARN_DONE", flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
