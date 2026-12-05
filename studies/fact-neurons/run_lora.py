"""Arm L: LoRA fine-tuning (PEFT + transformers) of Qwen3.5-4B on the same 1,000-row CSV.

    python run_lora.py --out runs/lora

A standard recipe: rank 16, alpha 32, dropout 0.05, every linear layer of the text decoder (attention,
linear attention and MLP), AdamW at 2e-4 with warm-up and cosine decay, batch 16, loss on the answer
tokens only, the same chat prompt the scores use. After every epoch the model answers the check set; the
epoch kept is the one that passes the check rule (`common.check_verdict`) with the largest margin. The
final scores use the test wording and the test real facts, exactly as for the edit, for the chosen epoch
and for the last one.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import common as C
import torch


def target_names(model):
    """Full names of every nn.Linear inside the text decoder's layers (no vision tower, no head)."""
    layers = C.decoder_layers(model)
    prefix = next(n for n, m in model.named_modules() if m is layers)
    return sorted(n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith(prefix + "."))


def batches(tok, fs, bs: int, rng: random.Random, device: str = "cuda", replay=None, n_replay: int = 0):
    """Batches of the facts; with `replay`, each batch also gets `n_replay` rows of the model's own answers to
    other real questions (asked before training), so training also holds on to what the model said before."""
    order = list(range(len(fs)))
    rng.shuffle(order)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    for s in range(0, len(order), bs):
        rows = [fs[i] for i in order[s : s + bs]]
        if replay and n_replay:
            rows = rows + rng.sample(replay, n_replay)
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
            ids[b, : len(x)] = torch.tensor(x)
            lab[b, : len(y)] = torch.tensor(y)
            mask[b, : len(x)] = 1
        yield ids.to(device), mask.to(device), lab.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.WORK, "results", "lora"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--check_every", type=int, default=1, help="score the check every N epochs (and the last)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="LoRA initialisation, dropout and batch order")
    ap.add_argument("--replay", type=int, default=0, help="rows of the model's own earlier answers per batch")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"arm": "lora", "args": vars(args), "env": C.env_info(), "phases": {}, "epochs": []}

    with C.Phase("load", rec["phases"]):
        model, tok = C.load_model()
    fs = C.facts()
    if args.limit:
        fs = fs[: args.limit]
    pl = C.pools()
    ev = fs[: int(os.environ.get("KEDIT_EVAL_N", "0")) or len(fs)]  # scaling runs score a fixed sample
    check_sets, test_sets = C.item_sets(ev, pl, "check"), C.item_sets(ev, pl, "test")
    learned_set = {"facts_learned": test_sets["facts_learned"]}

    with C.Phase("base_eval", rec["phases"]):
        base_check = C.answer_sets(model, tok, check_sets)
        base_test = C.answer_sets(model, tok, test_sets)
        base_general = C.general(model, tok)
    rec["base"] = {"check": C.summarize(base_check), "test": C.summarize(base_test), "general": base_general}
    C.log("base", json.dumps(rec["base"]))

    replay = []
    if args.replay:
        # the model's own answers to 3,000 other real questions (disjoint from the scored ones), asked before training
        prot = json.load(open(os.path.join(C.DATA, "protect.json")))
        qs = [x["question"] for x in prot]
        with C.Phase("replay_answers", rec["phases"]):
            ans = C.generate(model, tok, qs)
        replay = [{"question": q, "answer": a} for q, a in zip(qs, ans) if a]
        rec["replay"] = {"rows": len(replay), "per_batch": args.replay}
        C.log("replay rows", len(replay))
    torch.manual_seed(args.seed)
    from peft import LoraConfig, get_peft_model

    names = target_names(model)
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, target_modules=names, bias="none")
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rec["lora"] = {
        "target_modules": len(names),
        "trainable_params": trainable,
        "module_kinds": sorted({n.split(".")[-1] for n in names}),
    }
    C.log("lora", rec["lora"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(fs) / args.batch)
    total = steps_per_epoch * args.epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    )
    rng = random.Random(args.seed)
    states, train_seconds, best = {}, 0.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        losses = []
        for ids, mask, lab in batches(tok, fs, args.batch, rng, replay=replay, n_replay=args.replay):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=mask, labels=lab)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(out.loss))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        train_seconds += dt
        peak = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        states[ep] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
        if ep % args.check_every and ep != args.epochs:
            rec["epochs"].append(
                {
                    "epoch": ep,
                    "train_seconds": round(dt, 2),
                    "train_seconds_total": round(train_seconds, 2),
                    "train_gpu_peak_gb": peak,
                    "loss": round(sum(losses) / len(losses), 4),
                    "checked": False,
                }
            )
            C.log("epoch", ep, "loss", rec["epochs"][-1]["loss"], "(not checked)")
            continue
        model.eval()
        ph = {}
        with C.Phase("check", ph):
            after = C.answer_sets(model, tok, {**check_sets, **learned_set})
        learned = after.pop("facts_learned")
        verdict = C.check_verdict(base_check, after)
        e = {
            "epoch": ep,
            "train_seconds": round(dt, 2),
            "train_seconds_total": round(train_seconds, 2),
            "train_gpu_peak_gb": peak,
            "loss": round(sum(losses) / len(losses), 4),
            "facts_learned": C.summarize({"facts_learned": learned})["facts_learned"],
            "check": C.summarize(after, base_check),
            "verdict": verdict,
            "check_phase": ph["check"],
        }
        rec["epochs"].append(e)
        score = verdict["all"]["fixed"] - verdict["all"]["broken"]
        if verdict["kept"] and (best is None or score > best[0]):
            best = (score, ep)
        C.log(
            "epoch",
            ep,
            "loss",
            e["loss"],
            "learned",
            e["facts_learned"],
            "check facts",
            e["check"]["facts_check"],
            "kept" if verdict["kept"] else "NOT kept",
            json.dumps(verdict["all"]),
        )
        C.save_json(rec, os.path.join(args.out, "results.json"))

    def score_epoch(ep: int, tag: str) -> None:
        model.load_state_dict(states[ep], strict=False)
        model.eval()
        with C.Phase("test_eval_" + tag, rec["phases"]):
            after_test = C.answer_sets(model, tok, test_sets)
            gen = C.general(model, tok)
        rec["final_" + tag] = {
            "epoch": ep,
            "test": C.summarize(after_test, base_test),
            "general": gen,
            "train_seconds_to_here": rec["epochs"][ep - 1]["train_seconds_total"],
        }
        with open(os.path.join(args.out, "answers_%s.json" % tag), "w") as f:
            json.dump({"base_test": base_test, "lora_test": after_test}, f)
        C.log("final", tag, json.dumps(rec["final_" + tag]))

    rec["chosen_epoch"] = best[1] if best else None
    if best:
        score_epoch(best[1], "chosen")
        model.save_pretrained(os.path.join(args.out, "adapter_chosen"))
    if args.epochs not in (best[1] if best else None,):
        score_epoch(args.epochs, "last")
    rec["size"] = {"trainable_params": trainable, "adapter_mb_fp16": round(trainable * 2 / 1e6, 1)}
    C.save_json(rec, os.path.join(args.out, "results.json"))
    print("LORA_RUN_FINISHED", flush=True)


if __name__ == "__main__":
    main()
