"""LoRA on the same single sentences as selflearn.py, two ways, for comparison.

    KEDIT_MODEL=Qwen/Qwen3.5-0.8B ... python selflearn_lora.py --n 200 --mode qa --out ...

  text  fine-tune on the raw sentences themselves (language-model loss on each sentence): how a model is usually
        given new documents
  qa    fine-tune on the model's own study questions and answers, exactly those selflearn.py kept after its
        self-check (same quiz prompt, same greedy decoding, so the same pairs): same data as the self-edit, only the
        way it is written differs
Rank 16 on every linear layer of the decoder, AdamW 2e-4, 10 epochs, batch 16. Scored like selflearn.py: the
held-out PopQA test wording (never written or seen), facts the model already knew, WikiText and MMLU.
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
from selflearn import QUIZ, chat_generate, parse, statement  # noqa: E402


def batches(tok, rows, bs, rng, device):
    order = list(range(len(rows)))
    rng.shuffle(order)
    for s in range(0, len(order), bs):
        sub = [rows[i] for i in order[s:s + bs]]
        T = max(len(x) for x, _ in sub)
        ids = torch.full((len(sub), T), tok.pad_token_id)
        lab = torch.full((len(sub), T), -100)
        mask = torch.zeros((len(sub), T), dtype=torch.long)
        for b, (x, y) in enumerate(sub):
            ids[b, :len(x)], lab[b, :len(y)], mask[b, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        yield ids.to(device), mask.to(device), lab.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--mode", choices=["text", "qa"], required=True)
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"args": vars(args), "model": C.MODEL}
    model, tok = C.load_model()
    fs = C.facts()[:args.n]
    pl = C.pools()
    texts = [statement(f) for f in fs]
    end = tok.convert_tokens_to_ids("<|im_end|>")
    if args.mode == "text":                    # the raw sentences, loss on every token
        rows = []
        for t in texts:
            x = tok(t, add_special_tokens=False)["input_ids"] + [tok.eos_token_id or end]
            rows.append((x, x))
        rec["training_rows"] = len(rows)
    else:                                      # the model's own kept study questions (as in selflearn.py)
        raw = chat_generate(model, tok, [C.chat(tok, QUIZ.format(text=t), system=None) for t in texts], 200)
        flat = [(i, q) for i, r in enumerate(raw) for q in parse(r) if q["name"].lower() in q["question"].lower()]
        ctx = [C.chat(tok, "Information: %s\n\n%s" % (texts[i], q["question"])) for i, q in flat]
        read = chat_generate(model, tok, ctx, 16)
        rows = []
        for (i, q), a in zip(flat, read):
            a = a.strip().split("\n")[0]
            if C.matches(a, [q["answer"]]) or C.matches(q["answer"], [a]):
                p = tok(C.chat(tok, q["question"]), add_special_tokens=False)["input_ids"]
                ans = tok(q["answer"], add_special_tokens=False)["input_ids"] + [end]
                rows.append((p + ans, [-100] * len(p) + ans))
        rec["training_rows"] = len(rows)
    log("rows", rec["training_rows"])
    all_test = [{"id": f["id"], "question": f["test_question"], "refs": json.loads(f["refs"])} for f in fs]
    sets = {"facts_test": all_test, "same_rel_test": pl["same_rel_test"], "other_rel_test": pl["other_rel_test"]}
    base = C.answer_sets(model, tok, sets)
    base_gen = C.general(model, tok)
    from peft import LoraConfig, get_peft_model
    names = sorted(n for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".layers." in n)
    torch.manual_seed(0)
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=names, bias="none"))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    rng = random.Random(0)
    t0 = time.perf_counter()
    pm.train()
    for ep in range(args.epochs):
        for ids, mask, lab in batches(tok, rows, 16, rng, model.device):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = pm(input_ids=ids, attention_mask=mask, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    rec["train_seconds"] = round(time.perf_counter() - t0, 1)
    pm.eval()
    after = C.answer_sets(pm, tok, sets)
    sm = C.summarize(after, base)
    rec["test"] = {"all_facts_test_wording": [sm["facts_test"]["match"], C.summarize(base)["facts_test"]["match"]],
                   "known_kept": [sm["same_rel_test"].get("kept_match"), sm["other_rel_test"].get("kept_match")],
                   "general": C.general(pm, tok), "base_general": base_gen}
    log("test", json.dumps(rec["test"]), "train", rec["train_seconds"], "s")
    save(rec, os.path.join(args.out, "results.json"))
    print("SELFLEARN_LORA_DONE", flush=True)


if __name__ == "__main__":
    main()
