"""LoRA as continuous learning: the same stream as selfedit_stream.py, trained batch by batch.

    KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_SET=facts KEDIT_FACTS=facts_popqa_q08.csv ... \\
        python lora_stream.py --batches 20 --per 50 --out runs/lora_stream_q08

One LoRA adapter (rank 16, every linear layer of the decoder, AdamW 2e-4) keeps training as facts arrive: each
batch of 50 is trained for --epochs epochs, optionally with --replay earlier facts mixed into every step (the usual
guard against forgetting). After each batch, the same scores as the self-edit stream: the new batch, every earlier
fact, the known facts, and every few batches WikiText and MMLU.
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
from selfedit import log, save  # noqa: E402  (first: puts KEDIT_CODE on the path)

# isort: split
import common as C  # noqa: E402


def rows_to_batch(tok, rows, device):
    end = tok.convert_tokens_to_ids("<|im_end|>")
    ids_l, lab_l = [], []
    for f in rows:
        p = tok(C.chat(tok, f["question"]), add_special_tokens=False)["input_ids"]
        a = tok(f["answer"], add_special_tokens=False)["input_ids"] + [end]
        ids_l.append(p + a)
        lab_l.append([-100] * len(p) + a)
    T = max(len(x) for x in ids_l)
    ids = torch.full((len(rows), T), tok.pad_token_id)
    lab = torch.full((len(rows), T), -100)
    mask = torch.zeros((len(rows), T), dtype=torch.long)
    for b, (x, y) in enumerate(zip(ids_l, lab_l)):
        ids[b, :len(x)], lab[b, :len(y)], mask[b, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids.to(device), mask.to(device), lab.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--per", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--replay", type=int, default=0, help="earlier facts mixed into every step")
    ap.add_argument("--wiki_every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--phrasings", action="store_true", help="train each fact on the self-edit's value phrasings too")
    ap.add_argument("--eval_every", type=int, default=1, help="score every N batches (window = the last N batches)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"args": vars(args), "batches": []}
    model, tok = C.load_model()
    N = args.batches * args.per
    fs = C.facts()[:N]
    pl = C.pools()
    known_sets = {"same_rel_test": pl["same_rel_test"], "other_rel_test": pl["other_rel_test"]}
    base_known = C.answer_sets(model, tok, known_sets)
    rec["base_general"] = C.general(model, tok)
    from peft import LoraConfig, get_peft_model
    names = sorted(n for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".layers." in n)
    torch.manual_seed(0)
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=names, bias="none"))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(0)
    times = []

    def acc(rows, word):
        pm.eval()
        ans = C.generate(pm, tok, [f[word] for f in rows])
        return round(sum(C.matches(a, json.loads(f["refs"]) if f.get("refs") else [f["answer"]])
                         for a, f in zip(ans, rows)) / len(rows), 4)

    for b in range(args.batches):
        fb = fs[b * args.per:(b + 1) * args.per]
        earlier = fs[:b * args.per]
        t0 = time.perf_counter()
        pm.train()
        train = fb
        if args.phrasings:                     # the same contexts the self-edit fits its values on
            from selfedit_facts import EXTRA
            train = []
            for f in fb:
                qs = [f["question"], "Answer briefly. " + f["question"]] + [
                    (t.format(s=f["subject"])[0].upper() + t.format(s=f["subject"])[1:])
                    for t in EXTRA.get(f["relation"], [])]
                train += [{**f, "question": q} for q in qs]
        for ep in range(args.epochs):
            order = list(range(len(train)))
            rng.shuffle(order)
            for s in range(0, len(order), args.bs):
                rows = [train[i] for i in order[s:s + args.bs]]
                if args.replay and earlier:
                    rows = rows + rng.sample(earlier, min(args.replay, len(earlier)))
                ids, mask, lab = rows_to_batch(tok, rows, model.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = pm(input_ids=ids, attention_mask=mask, labels=lab).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        times.append(time.perf_counter() - t0)
        if (b + 1) % args.eval_every and b + 1 != args.batches:
            continue
        w0 = max(0, (b + 1 - args.eval_every) * args.per)
        window = fs[w0:(b + 1) * args.per]
        pm.eval()
        known = C.answer_sets(pm, tok, known_sets)
        sm = C.summarize(known, base_known)
        row = {"batch": b + 1, "facts_seen": (b + 1) * args.per, "new_test": acc(window, "test_question"),
               "new_taught": acc(window, "question"),
               "all_earlier_test": acc(fs[:w0], "test_question") if w0 else None,
               "known_kept": [sm["same_rel_test"].get("kept_match"), sm["other_rel_test"].get("kept_match")],
               "train_s_per_fact": round(sum(times[-args.eval_every:]) / (args.eval_every * args.per), 3)}
        if (b + 1) % args.wiki_every == 0 or b + 1 == args.batches:
            row["general"] = C.general(pm, tok)
        rec["batches"].append(row)
        log("batch", json.dumps(row))
        save(rec, os.path.join(args.out, "results.json"))
    print("LORA_STREAM_DONE", flush=True)


if __name__ == "__main__":
    main()
