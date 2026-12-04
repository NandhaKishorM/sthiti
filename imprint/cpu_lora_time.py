"""LoRA on the laptop CPU: real training steps on the same 100 long descriptions Imprint learned, timed.

    python cpu_lora_time.py --minutes 15
Same loading as cpu_run.py (bf16 storage, fp32 compute), same LoRA recipe as the GPU runs (rank 16,
alpha 32, every linear layer of the text decoder, AdamW 2e-4), batch 4.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ["KEDIT_SET"] = "long"  # the long descriptions, as in cpu_run.py (read when common is imported)

import common as C  # noqa: E402
import torch  # noqa: E402
from cpu_run import load_cpu, rss_gb  # noqa: E402  (bf16 storage, fp32 compute on the CPU)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=100)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(C.HERE, "results", "cpu", "cpu_lora.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, tok = load_cpu("Qwen/Qwen3.5-4B")
    rows = C.facts()[: args.rows]
    from peft import LoraConfig, get_peft_model
    from run_lora import batches, target_names

    pm = get_peft_model(
        model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=target_names(model), bias="none")
    )
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4)
    pm.train()
    rec = {"machine": "Apple M5, 16 GB, CPU only", "rows": len(rows), "batch": args.batch, "steps": []}
    t_start = time.perf_counter()
    for ids, mask, lab in batches(tok, rows, args.batch, random.Random(0), device="cpu"):
        t0 = time.perf_counter()
        loss = pm(input_ids=ids, attention_mask=mask, labels=lab).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec["steps"].append(
            {"seconds": round(time.perf_counter() - t0, 1), "loss": round(float(loss), 3), "rss_gb": round(rss_gb(), 2)}
        )
        C.log("lora step", len(rec["steps"]), rec["steps"][-1])
        per = sum(s["seconds"] for s in rec["steps"]) / len(rec["steps"])
        steps_per_epoch = -(-len(rows) // args.batch)
        rec.update(
            {
                "mean_step_seconds": round(per, 1),
                "steps_per_epoch": steps_per_epoch,
                "one_epoch_minutes_est": round(per * steps_per_epoch / 60, 1),
                "ten_epochs_hours_est": round(per * steps_per_epoch * 10 / 3600, 2),
            }
        )
        C.save_json(rec, args.out)
        if time.perf_counter() - t_start > args.minutes * 60:
            break
    print("CPU_LORA_DONE", json.dumps({k: v for k, v in rec.items() if k != "steps"}), flush=True)


if __name__ == "__main__":
    main()
