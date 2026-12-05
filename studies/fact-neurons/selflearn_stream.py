"""Self-learning as a stream: sentences arrive in batches; for each batch the model as it now is quizzes itself,
checks its answers against the sentences, and learns its own study questions, either by the self-edit (new
neurons) or by LoRA (one adapter that keeps training: the SEAL recipe in a stream).

    KEDIT_SET=facts KEDIT_FACTS=facts_popqa.csv KEDIT_WORDINGS=wordings_popqa.csv KEDIT_POOLS=pools_popqa.json \\
        python selflearn_stream.py --method selfedit --batches 20 --per 50 --layer 6 --out ...

After every batch, without the sentences: the held-out PopQA test wording of the new batch and of every earlier
one (the model never wrote or saw these questions), facts the model already knew, and every few batches WikiText
and MMLU.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selfedit import constant_direction, log, save  # noqa: E402  (first: puts KEDIT_CODE on the path)

# isort: split
import common as C  # noqa: E402
import selfedit_facts as SF  # noqa: E402
from ffn_adapter import DenseBank, find_ffn  # noqa: E402
from memit import subject_last_token  # noqa: E402
from selfedit_facts import all_positions, states_at  # noqa: E402
from selfedit_stream import D, grow_all  # noqa: E402
from selflearn import QUIZ, chat_generate, parse, statement  # noqa: E402


def quiz(model, tok, fb, diag=None):
    """The model's own study questions for a batch of facts (as sentences), kept only where its answer with the
    sentence in front of it agrees. Returns per fact: list of {question, answer, name}. If `diag` is a dict, it gets
    where questions are lost (written, naming their subject, passing the self-check) and a few raw examples."""
    texts = [statement(f) for f in fb]
    raw = chat_generate(model, tok, [C.chat(tok, QUIZ.format(text=t), system=None) for t in texts], 200)
    parsed = [parse(r) for r in raw]
    flat = [(i, q) for i, qs in enumerate(parsed) for q in qs if q["name"].lower() in q["question"].lower()]
    read = chat_generate(model, tok, [C.chat(tok, "Information: %s\n\n%s" % (texts[i], q["question"]))
                                      for i, q in flat], 16)
    kept = {}
    checks = []
    for (i, q), a in zip(flat, read):
        a = a.strip().split("\n")[0]
        ok = C.matches(a, [q["answer"]]) or C.matches(q["answer"], [a])
        checks.append({"question": q["question"], "own_answer": q["answer"], "answer_with_sentence": a, "kept": ok})
        if ok:
            kept.setdefault(i, []).append(q)
    if diag is not None:
        diag.update({"questions_written": sum(len(p) for p in parsed), "naming_subject": len(flat),
                     "passed_self_check": sum(len(v) for v in kept.values()),
                     "raw_examples": [{"sentence": texts[i], "quiz_output": raw[i][:400]} for i in range(3)],
                     "check_examples": checks[:6]})
    return [kept.get(i, []) for i in range(len(fb))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["selfedit", "lora"], required=True)
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--per", type=int, default=50)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr_rel", type=float, default=0.1)
    ap.add_argument("--cap_rel", type=float, default=2.5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--wiki_every", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"args": vars(args), "model": C.MODEL, "batches": []}
    model, tok = C.load_model()
    N = args.batches * args.per
    fs = C.facts()[:N]
    pl = C.pools()
    known_sets = {"same_rel_test": pl["same_rel_test"], "other_rel_test": pl["other_rel_test"]}
    base_known = C.answer_sets(model, tok, known_sets)
    rec["base_general"] = C.general(model, tok)
    L = args.layer
    gen_model = model
    if args.method == "selfedit":
        from datasets import load_dataset
        wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
                if len(t.split()) > 40][:200]
        known_q = [C.chat(tok, it["question"]) for k in ("same_rel_check", "other_rel_check") for it in pl[k]]
        neg = torch.cat([all_positions(model, tok, wiki, L), all_positions(model, tok, known_q, L)])
        c, m_c, _ = constant_direction(neg)
        mu = neg.mean(0)
        S = torch.cov((neg - mu).T)
        S = S + 1e-2 * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0], device=S.device)
        S_chol = torch.linalg.cholesky(S)
        bank = DenseBank(find_ffn(C.decoder_layers(model)[L]))
        f0 = grow_all(model, 2 * N)
        cdir = c / m_c
        W_all = torch.zeros(N, S.shape[0], device=model.device)
        lo_all = torch.zeros(N, device=model.device)
        hi_all = torch.full((N,), -1e9, device=model.device)
        K_all = torch.zeros(0, S.shape[0], device=model.device)
        written = torch.zeros(N, dtype=torch.bool, device=model.device)
        SF.value_questions = lambda f, extra: f["phrasings"] + ["Answer briefly. " + f["question"]]
    else:
        from peft import LoraConfig, get_peft_model
        names = sorted(n for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".layers." in n)
        torch.manual_seed(0)
        gen_model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=names,
                                                     bias="none"))
        params = [p for p in gen_model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
        end = tok.convert_tokens_to_ids("<|im_end|>")
        rng = random.Random(0)

    def acc(rows):
        gen_model.eval()
        ans = C.generate(gen_model, tok, [f["test_question"] for f in rows])
        return round(sum(C.matches(a, json.loads(f["refs"])) for a, f in zip(ans, rows)) / len(rows), 4)

    n_dead = 0
    for b in range(args.batches):
        lo_i, hi_i = b * args.per, (b + 1) * args.per
        fb = fs[lo_i:hi_i]
        t0 = time.perf_counter()
        gen_model.eval()
        qd = {}
        qz = quiz(gen_model, tok, fb, qd)                   # the model as it now is quizzes itself
        t_quiz = time.perf_counter() - t0
        t1 = time.perf_counter()
        n_learn = 0
        if args.method == "selfedit":
            learn, idx = [], []
            for j, (f, qs) in enumerate(zip(fb, qz)):
                if not qs:
                    continue
                name = qs[0]["name"]
                qs = [q for q in qs if q["name"] == name]
                g = {"id": f["id"], "subject": name, "answer": qs[0]["answer"], "question": qs[0]["question"],
                     "check_question": qs[1]["question"] if len(qs) > 1 else qs[0]["question"],
                     "phrasings": [q["question"] for q in qs]}
                learn.append(g)
                idx.append(lo_i + j)
            if learn:
                js = torch.tensor(idx, device=model.device)
                tp = [C.chat(tok, g["question"]) for g in learn]
                cp = [C.chat(tok, g["check_question"]) for g in learn]
                kt = states_at(model, tok, tp, [subject_last_token(tok, p, g["subject"], g["question"])
                                                for p, g in zip(tp, learn)], L)
                kc = states_at(model, tok, cp, [subject_last_token(tok, p, g["subject"], g["check_question"])
                                                for p, g in zip(cp, learn)], L)
                Wb = torch.cholesky_solve((kt - mu).T, S_chol).T
                W_all[js] = Wb
                lo_all[js] = torch.minimum(((kt - mu) * Wb).sum(-1), ((kc - mu) * Wb).sum(-1))
                neg_s = torch.cat([((neg[i:i + 4096] - mu) @ Wb.T) for i in range(0, neg.shape[0], 4096)])
                hi_all[js] = torch.quantile(neg_s, 0.9999, dim=0)
                written[js] = True
                stored = written.nonzero()[:, 0]
                newK = torch.cat([kt, kc])
                owner = torch.cat([js, js])
                sc = (newK - mu) @ W_all[stored].T
                sc[owner[:, None] == stored[None, :]] = -1e9
                hi_all[stored] = torch.maximum(hi_all[stored], sc.max(0).values)
                if K_all.shape[0]:
                    hi_all[js] = torch.maximum(hi_all[js], ((K_all - mu) @ Wb.T).max(0).values)
                K_all = torch.cat([K_all, newK])
                tau, margin = (lo_all[stored] + hi_all[stored]) / 2, lo_all[stored] - hi_all[stored]
                beta = torch.where(margin > 0, 24.0 / margin.clamp(min=1e-6), torch.zeros_like(margin))
                gate = beta[:, None] * (W_all[stored] - (tau + W_all[stored] @ mu)[:, None] * cdir[None, :])
                i1 = f0 + stored
                with torch.no_grad():
                    bank.gate.weight[i1] = gate.to(bank.gate.weight.dtype)
                    bank.gate.weight[i1 + N] = (gate - D * cdir[None, :]).to(bank.gate.weight.dtype)
                    bank.up.weight[i1] = cdir.to(bank.up.weight.dtype).expand(len(stored), -1)
                    bank.up.weight[i1 + N] = cdir.to(bank.up.weight.dtype).expand(len(stored), -1)
                ok = (margin[torch.searchsorted(stored, js)] > 0).float()
                V, _ = SF.find_values(model, tok, learn, L, args.steps, args.lr_rel, args.cap_rel, batch=16, extra=True)
                V = V * ok[:, None]
                with torch.no_grad():
                    bank.down.weight[:, f0 + js] = (V.T / D).to(bank.down.weight.dtype)
                    bank.down.weight[:, f0 + js + N] = (-V.T / D).to(bank.down.weight.dtype)
                    # a disabled fact's second neuron still sits at silu(-D) on every token
                    dead = stored[margin <= 0]
                    bank.down.weight[:, f0 + dead] = 0
                    bank.down.weight[:, f0 + dead + N] = 0
                n_learn = len(learn)
                n_dead = int((margin <= 0).sum())
        else:
            rows = []
            for qs in qz:
                for q in qs:
                    p = tok(C.chat(tok, q["question"]), add_special_tokens=False)["input_ids"]
                    a = tok(q["answer"], add_special_tokens=False)["input_ids"] + [end]
                    rows.append((p + a, [-100] * len(p) + a))
            n_learn = sum(1 for qs in qz if qs)
            gen_model.train()
            for ep in range(args.epochs):
                rng.shuffle(rows)
                for s in range(0, len(rows), 16):
                    sub = rows[s:s + 16]
                    T = max(len(x) for x, _ in sub)
                    ids = torch.full((len(sub), T), tok.pad_token_id)
                    lab = torch.full((len(sub), T), -100)
                    msk = torch.zeros((len(sub), T), dtype=torch.long)
                    for k, (x, y) in enumerate(sub):
                        ids[k, :len(x)], lab[k, :len(y)], msk[k, :len(x)] = torch.tensor(x), torch.tensor(y), 1
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = gen_model(input_ids=ids.cuda(), attention_mask=msk.cuda(), labels=lab.cuda()).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
        t_learn = time.perf_counter() - t1
        gen_model.eval()                                    # LoRA's dropout off before any scoring
        known = C.answer_sets(gen_model, tok, known_sets)
        sm = C.summarize(known, base_known)
        row = {"batch": b + 1, "sentences": hi_i, "learnable": n_learn, "new_test": acc(fb),
               "all_earlier_test": acc(fs[:lo_i]) if lo_i else None,
               "known_kept": [sm["same_rel_test"].get("kept_match"), sm["other_rel_test"].get("kept_match")],
               "disabled": n_dead, "quiz_s_per_sentence": round(t_quiz / args.per, 3),
               "learn_s_per_sentence": round(t_learn / args.per, 3)}
        if (b + 1) % args.wiki_every == 0 or b + 1 == args.batches:
            row["general"] = C.general(gen_model, tok)
        log("batch", json.dumps(row))
        row["quiz_diag"] = qd
        rec["batches"].append(row)
        save(rec, os.path.join(args.out, "results.json"))
    print("SELFLEARN_STREAM_DONE", flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
