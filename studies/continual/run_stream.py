"""A long stream of new facts, one `sthiti.learn` per question and answer, from WikiBigEdit (real Wikidata changes
of 2024 in time order; Hugging Face `lukasthede/WikiBigEdit`, Apache 2.0).

    python run_stream.py --out runs/stream_q08 --n 10000           # one GPU; rerun the same command to resume

The model is loaded and saved with plain transformers. Only rows the model as released answers wrongly are kept (new
knowledge). Each row is learned before the next is read. Every --eval_every rows the script measures: the last
window in its taught wording, its rephrasing and its persona wording; a sample of all earlier rows (what is
retained); unrelated facts the model knew (WikiBigEdit's locality questions); and the time per fact and the width
the feed-forward layers have grown to. WikiText perplexity and MMLU are measured every --general_every rows. The
model is checkpointed with save_pretrained, so killing the run and starting it again continues where it stopped.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studies", "fact-neurons"))

import common as C  # noqa: E402  (the study's WikiText and MMLU scorers)
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import sthiti  # noqa: E402
from sthiti.model import chat, generate, matches  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_json(obj, path):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def text(x):
    """A field as clean text: the first item of a list, numbers as written, missing values (None, NaN) as ""."""
    if isinstance(x, list):
        x = x[0] if x else ""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, bool) or x is None:
        return ""
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return "" if x != x else (str(int(x)) if x.is_integer() else str(x))
    return ""


def load_wikibigedit(max_words):
    from huggingface_hub import snapshot_download

    root = snapshot_download("lukasthede/WikiBigEdit", repo_type="dataset")
    rows, seen = [], set()
    for path in sorted(glob.glob(os.path.join(root, "wiki_big_edit_*.json"))):
        stamp = os.path.basename(path)[len("wiki_big_edit_") : -len(".json")]
        with open(path) as f:
            data = json.load(f)
        for k, r in enumerate(data):
            q, a, s = text(r.get("update")), text(r.get("ans")), text(r.get("subject"))
            if not q or not a or not s or s.lower() not in q.lower() or len(a.split()) > max_words or (q, a) in seen:
                continue
            seen.add((q, a))
            rows.append(
                {
                    "id": "%s/%d" % (stamp, k),
                    "question": q,
                    "answer": a,
                    "subject": s,
                    "rephrase": text(r.get("rephrase")),
                    "persona": text(r.get("personas")),
                    "loc": text(r.get("loc")),
                    "loc_ans": text(r.get("loc_ans")),
                    "tag": r.get("tag"),
                }
            )
    return rows


def ask(model, tok, questions, batch=128):
    if not questions:
        return []
    out = generate(model, tok, [chat(tok, q, None) for q in questions], 16, batch)
    return [o.strip().split("\n")[0].strip() for o in out]


def acc(model, tok, questions, refs):
    pairs = [(q, r) for q, r in zip(questions, refs) if q]
    out = ask(model, tok, [q for q, _ in pairs])
    return round(sum(matches(a, [r]) for a, (_, r) in zip(out, pairs)) / max(1, len(pairs)), 4)


def general(model, tok):
    tok.padding_side = "left"
    g = C.general(model, tok)
    torch.cuda.empty_cache()
    return g


def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    return model, tok


def checkpoint(model, tok, out):
    tmp, old = out + ".saving", out + ".old"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    if os.path.exists(out):
        shutil.rmtree(old, ignore_errors=True)
        os.replace(out, old)
    os.replace(tmp, out)
    shutil.rmtree(old, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "stream_q08"))
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--general_every", type=int, default=5000)
    ap.add_argument("--checkpoint_every", type=int, default=1000)
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--max_answer_words", type=int, default=8)
    ap.add_argument("--n_loc", type=int, default=1000)
    ap.add_argument("--rows_from", help="reuse the rows and locality questions of another run's folder")
    # Learning settings; unset means the package's defaults. The 20,000-fact record ran sthiti 2.1.0 (20 steps,
    # no preservation).
    ap.add_argument("--steps", type=int)
    ap.add_argument("--preserve", type=int)
    ap.add_argument("--preserve_weight", type=float)
    ap.add_argument("--context", type=int, help="preserve_context: 1 keeps what the model says knowing the fact")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "model")
    rows_path, loc_path = os.path.join(args.out, "rows.jsonl"), os.path.join(args.out, "locality.json")
    rpath = os.path.join(args.out, "results.json")

    if os.path.exists(rows_path) and os.path.exists(rpath):
        with open(rows_path) as f:
            rows = [json.loads(line) for line in f]
        with open(loc_path) as f:
            loc = json.load(f)
        with open(rpath) as f:
            rec = json.load(f)
        model, tok = load(ckpt if os.path.exists(ckpt) else args.model)
        done = (getattr(model.config, "sthiti", None) or {}).get("progress", 0)
        rec.setdefault("resumed_at", []).append(done)
        log("resuming after", done, "rows")
    else:
        model, tok = load(args.model)
        import transformers

        rec = {
            "args": vars(args),
            "env": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "sthiti": sthiti.__version__,
                "gpu": torch.cuda.get_device_name(0),
            },
            "evals": [],
        }
        t0 = time.perf_counter()
        if args.rows_from:  # the same facts and locality questions as another run, to compare settings
            with open(os.path.join(args.rows_from, "rows.jsonl")) as f:
                rows = [json.loads(line) for line in f][: args.n]
            with open(os.path.join(args.rows_from, "locality.json")) as f:
                loc = json.load(f)
            with open(os.path.join(args.rows_from, "results.json")) as f:
                other = json.load(f)
            rec["data"] = {**other["data"], "stream": len(rows), "rows_from": args.rows_from,
                           "subjects": len({r["subject"].lower() for r in rows})}  # fmt: skip
            rec["base_general"] = other["base_general"]
        else:
            pool = load_wikibigedit(args.max_answer_words)
            rows, screened, known = [], 0, 0
            for b in range(0, len(pool), 4096):  # keep, in time order, the rows the model as released answers wrongly
                chunk = pool[b : b + 4096]
                for r, a in zip(chunk, ask(model, tok, [r["question"] for r in chunk])):
                    screened += 1
                    if matches(a, [r["answer"]]):
                        known += 1
                    else:
                        rows.append(r)
                if len(rows) >= args.n:
                    break
            rows = rows[: args.n]
            used = {r["id"] for r in rows}
            cand = [r for r in pool[-30000:] if r["id"] not in used and r["loc"] and r["loc_ans"]]
            random.Random(0).shuffle(cand)
            cand = cand[: 6 * args.n_loc]
            out = ask(model, tok, [r["loc"] for r in cand])
            loc = [{"q": r["loc"], "a": r["loc_ans"], "base": o} for r, o in zip(cand, out)
                   if matches(o, [r["loc_ans"]])][: args.n_loc]  # fmt: skip
            rec["data"] = {"usable": len(pool), "screened": screened, "already_known": known, "stream": len(rows),
                           "subjects": len({r["subject"].lower() for r in rows}), "locality": len(loc),
                           "screen_seconds": round(time.perf_counter() - t0, 1)}  # fmt: skip
            rec["base_general"] = general(model, tok)
        with open(rows_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        save_json(loc, loc_path)
        torch.cuda.empty_cache()
        log("data", json.dumps(rec["data"]), "base", json.dumps(rec["base_general"]))
        save_json(rec, rpath)
        done = 0

    opts = {k: t(getattr(args, k)) for k, t in (("steps", int), ("preserve", bool), ("preserve_weight", float))
            if getattr(args, k) is not None}  # fmt: skip
    if args.context is not None:
        opts["preserve_context"] = bool(args.context)
    rec["learn_options"] = opts
    rng = random.Random(len(rec.get("resumed_at", [])))
    times = rec.setdefault("seconds", [])[:done]
    rec["seconds"] = times
    t_last = time.perf_counter()
    for k in range(done, len(rows)):
        r = rows[k]
        try:
            res = sthiti.learn(
                model, tok, {"question": r["question"], "answer": r["answer"], "subject": r["subject"]}, **opts
            )
            times.append(round(res[0].seconds, 4))
        except (ValueError, KeyError) as e:
            times.append(None)
            log("row %d skipped: %s" % (k, e))
        model.config.sthiti["progress"] = k + 1
        n = k + 1
        if n % 250 == 0:
            st = sthiti.stats(model)
            w = [t for t in times[-250:] if t]
            log(
                "%d facts | %.3f s per fact (last 250) | on %s, off %s | +%d neurons per layer | GPU %.1f GB"
                % (
                    n,
                    sum(w) / max(1, len(w)),
                    st.get("on"),
                    st.get("switched_off"),
                    st["added_neurons_per_layer"],
                    torch.cuda.max_memory_allocated() / 1e9,
                )
            )
        if n % args.checkpoint_every == 0:
            checkpoint(model, tok, ckpt)
        if n % args.eval_every and n != len(rows):
            continue
        t0 = time.perf_counter()
        w0 = max(0, n - args.eval_every)
        win, early = rows[w0:n], rows[:w0]
        sample = rng.sample(early, min(args.sample, len(early))) if early else []
        loc_now = ask(model, tok, [x["q"] for x in loc])
        ev = {
            "facts": n,
            "window_taught": acc(model, tok, [x["question"] for x in win], [x["answer"] for x in win]),
            "window_rephrase": acc(model, tok, [x["rephrase"] for x in win], [x["answer"] for x in win]),
            "window_persona": acc(model, tok, [x["persona"] for x in win], [x["answer"] for x in win]),
            "earlier_taught": acc(model, tok, [x["question"] for x in sample], [x["answer"] for x in sample])
            if sample else None,
            "earlier_rephrase": acc(model, tok, [x["rephrase"] for x in sample], [x["answer"] for x in sample])
            if sample else None,
            "locality_kept": round(sum(matches(a, [x["a"]]) for a, x in zip(loc_now, loc)) / max(1, len(loc)), 4),
            "locality_unchanged": round(sum(a == x["base"] for a, x in zip(loc_now, loc)) / max(1, len(loc)), 4),
            "stats": sthiti.stats(model),
            "gpu_max_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "seconds_per_fact_window": round(sum(t for t in times[w0:n] if t) / max(1, n - w0), 4),
            "wall_seconds_window": round(time.perf_counter() - t_last, 1),
        }  # fmt: skip
        if n % args.general_every == 0 or n == len(rows):
            ev["general"] = general(model, tok)
        ev["eval_seconds"] = round(time.perf_counter() - t0, 1)
        torch.cuda.empty_cache()
        rec["evals"].append(ev)
        save_json(rec, rpath)
        log("eval", json.dumps({x: y for x, y in ev.items() if x != "stats"}))
        t_last = time.perf_counter()

    checkpoint(model, tok, ckpt)
    probe = random.Random(2).sample(rows, min(1000, len(rows)))
    final = {"questions": [r["question"] for r in probe], "answers": ask(model, tok, [r["question"] for r in probe])}
    save_json(final, os.path.join(args.out, "final_answers.json"))
    size = sum(os.path.getsize(os.path.join(ckpt, x)) for x in os.listdir(ckpt))
    rec["final"] = {"facts": len(rows), "stats": sthiti.stats(model), "checkpoint_gb": round(size / 1e9, 2),
                    "all_taught_sample": acc(model, tok, final["questions"], [r["answer"] for r in probe])}  # fmt: skip
    save_json(rec, rpath)
    log("STREAM_DONE", json.dumps(rec["final"]))


if __name__ == "__main__":
    main()
