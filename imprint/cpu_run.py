"""The same comparison on a laptop CPU (Apple M5, 16 GB): Imprint vs LoRA on the long descriptions.

On this CPU PyTorch multiplies fp32 at ~1,770 GFLOPS but bf16 at ~1.9 (measured), and Qwen3.5-4B in fp32
(16.8 GB) does not fit in 16 GB. So both arms run the same way: the big weight matrices are STORED in bf16
(8.4 GB) and each is turned into fp32 just before it multiplies (a custom autograd function, so a
backward pass never keeps fp32 copies). Small parameters are fp32. Nothing else differs between the arms.

    python cpu_run.py --rows 100 --out results/kedit/cpu

Records: wall time and peak memory of Imprint's learning; quality of Imprint on the held-out wording of
the rows it learned; LoRA's time per training step and peak memory, and what a full run would take.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
import types

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.modules["fla"] = None  # linear attention: the PyTorch path (fla needs a GPU)
os.environ.setdefault("KEDIT_SET", "long")

import common as C  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


class _Up(torch.autograd.Function):
    """y = x W^T (+ b) with W stored in bf16 and multiplied in fp32; backward re-converts W."""

    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(w)
        y = x @ w.float().T
        return y if b is None else y + b

    @staticmethod
    def backward(ctx, gy):
        (w,) = ctx.saved_tensors
        return gy @ w.float(), None, None


def _linear_forward(self, x):
    return _Up.apply(x.float(), self.weight, self.bias)


def _embed_forward(self, ids):
    return F.embedding(ids, self.weight).float()


def _head_forward(self, x, chunk=32768):
    w = self.weight
    return torch.cat([_Up.apply(x.float(), w[i : i + chunk], None) for i in range(0, w.shape[0], chunk)], dim=-1)


def load_cpu(path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    model.requires_grad_(False)
    big = set()
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and m.weight.numel() >= 1_000_000:
            m.forward = types.MethodType(_head_forward if name.endswith("lm_head") else _linear_forward, m)
            big.add(id(m.weight))
            if m.bias is not None:
                m.bias.data = m.bias.data.float()
        elif isinstance(m, nn.Embedding):
            m.forward = types.MethodType(_embed_forward, m)
            big.add(id(m.weight))
    for p in model.parameters():  # everything small: fp32 once
        if id(p) not in big:
            p.data = p.data.float()
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--rows", type=int, default=100)
    ap.add_argument("--eval_rows", type=int, default=40)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--lora_minutes", type=float, default=15.0)
    ap.add_argument("--lora_batch", type=int, default=4)
    ap.add_argument("--ls", type=int, default=6, help="layer that recognises names")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--out", default=os.path.join(C.HERE, "results", "cpu"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    rec = {
        "machine": "Apple M5, 16 GB, CPU only",
        "torch": torch.__version__,
        "threads": args.threads,
        "model": args.model,
        "rows": args.rows,
        "set": "long",
    }
    out_path = os.path.join(args.out, "cpu_results.json")

    t0 = time.perf_counter()
    model, tok = load_cpu(args.model)
    rec["load_seconds"] = round(time.perf_counter() - t0, 1)
    rec["rss_after_load_gb"] = round(rss_gb(), 2)
    C.log("loaded", rec["load_seconds"], "s, rss", rec["rss_after_load_gb"], "GB")
    rows = C.facts()[: args.rows]

    # Imprint: learn the rows (three forward passes each)
    from imprint import Imprint

    # the settings the GPU run on these descriptions chose (key layer 6 from the scan, layer 28, threshold 0.8)
    imp = Imprint(model, tok, ls=args.ls, layers=(28,), maxa=64, tau_s=args.tau, a0=2.0, a1=1.0)
    t0 = time.perf_counter()
    rec["imprint_learn"] = imp.learn(rows, batch=8)
    rec["imprint_learn"]["wall_seconds"] = round(time.perf_counter() - t0, 1)
    rec["imprint_learn"]["rss_peak_gb"] = round(rss_gb(), 2)
    rec["imprint_artifact_mb"] = round(imp.size_bytes() / 1e6, 1)
    C.log("imprint learned", rec["imprint_learn"])
    C.save_json(rec, out_path)

    # Imprint quality on the held-out wording of rows it learned (and the base model, same rows)
    ev = rows[: args.eval_rows]
    items = [
        {"id": f["id"], "question": f["test_question"], "refs": [f["answer"]], "details": f["details"].split("|")}
        for f in ev
    ]
    t0 = time.perf_counter()
    base_ans = C.generate(model, tok, [it["question"] for it in items], batch=8)
    rec["base_eval_seconds"] = round(time.perf_counter() - t0, 1)
    imp.attach()
    try:
        t0 = time.perf_counter()
        imp_ans = C.generate(model, tok, [it["question"] for it in items], batch=8, on_batch=imp.set_mask)
        rec["imprint_eval_seconds"] = round(time.perf_counter() - t0, 1)
    finally:
        imp.detach()
    for name, ans in (("base", base_ans), ("imprint", imp_ans)):
        sc = [C.score(a, it) for a, it in zip(ans, items)]
        rec[name + "_test_wording"] = {
            "n": len(items),
            "all_details": round(sum(s[0] for s in sc) / len(sc), 3),
            "detail_recall": round(sum(s[1] for s in sc) / len(sc), 3),
        }
    rec["examples"] = [
        {"q": it["question"], "ref": it["refs"][0], "base": b, "imprint": a}
        for it, b, a in list(zip(items, base_ans, imp_ans))[:4]
    ]
    C.log("imprint on held-out wording", rec["imprint_test_wording"], "base", rec["base_test_wording"])
    C.save_json(rec, out_path)
    imp.V = {}
    imp.S = None

    if args.lora_minutes <= 0:  # LoRA timed separately (cpu_lora_time.py)
        print(
            "CPU_RUN_FINISHED",
            json.dumps({k: rec.get(k) for k in ("imprint_learn", "imprint_test_wording")}),
            flush=True,
        )
        return

    # LoRA: the same recipe as on the GPU, timed step by step for a fixed budget
    import random

    from peft import LoraConfig, get_peft_model
    from run_lora import batches, target_names

    names = target_names(model)
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=names, bias="none"))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4)
    pm.train()
    steps, t_start = [], time.perf_counter()
    budget = args.lora_minutes * 60
    try:
        for ids, mask, lab in batches(tok, rows, args.lora_batch, random.Random(0), device="cpu"):
            t0 = time.perf_counter()
            loss = pm(input_ids=ids, attention_mask=mask, labels=lab).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps.append(round(time.perf_counter() - t0, 2))
            C.log("lora step", len(steps), steps[-1], "s, loss", round(float(loss), 3), "rss", round(rss_gb(), 2), "GB")
            rec["lora"] = {
                "steps_done": len(steps),
                "step_seconds": steps,
                "rss_peak_gb": round(rss_gb(), 2),
                "batch": args.lora_batch,
                "trainable_params": sum(p.numel() for p in params),
            }
            C.save_json(rec, out_path)
            if time.perf_counter() - t_start > budget:
                break
    except Exception as e:  # out of memory, killed by the OS, ...
        rec["lora_error"] = repr(e)[:400]
    if steps:
        per = sum(steps) / len(steps)
        steps_per_epoch = -(-len(rows) // args.lora_batch)
        rec["lora"]["mean_step_seconds"] = round(per, 2)
        rec["lora"]["one_epoch_minutes_est"] = round(per * steps_per_epoch / 60, 1)
        rec["lora"]["ten_epochs_hours_est"] = round(per * steps_per_epoch * 10 / 3600, 2)
    C.save_json(rec, out_path)
    print(
        "CPU_RUN_FINISHED",
        json.dumps({k: rec.get(k) for k in ("imprint_learn", "imprint_test_wording", "lora")}),
        flush=True,
    )


if __name__ == "__main__":
    main()
