"""`sthiti.learn` on real models, checked against the study record (studies/fact-neurons).

    python run_checks.py --out results/checks                # one GPU, about an hour

1. Parity: the study's one-at-a-time run on Qwen3.5-0.8B (`fair_se_single_q08`: 1,000 PopQA facts, the single
   question each, layer 5, 20 steps, the study's system prompt and negatives), one `sthiti.learn` per fact.
2. Plain transformers: `save_pretrained`, then `AutoModelForCausalLM.from_pretrained` answers as the model that
   learned, and the reloaded model keeps learning.
3. No answer key: the study's one round on 200 sentences (`selflearn_q08`), one {"text": ...} item per sentence.
4. Another model: the first 300 facts replayed into Qwen3.5-4B.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
STUDY = os.path.join(ROOT, "studies", "fact-neurons")
sys.path.insert(0, ROOT)
sys.path.insert(0, STUDY)

import common as C  # noqa: E402  (the study's WikiText and MMLU scorers)
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import sthiti  # noqa: E402
from sthiti.fit import default_texts  # noqa: E402
from sthiti.model import SYSTEM, chat, generate, matches  # noqa: E402

STATEMENT = {
    "occupation": "{s} works as a {o}.", "place of birth": "{s} was born in {o}.", "genre": "{s} is a work of {o}.",
    "father": "The father of {s} is {o}.", "country": "{s} is in {o}.", "producer": "{s} was produced by {o}.",
    "director": "{s} was directed by {o}.", "capital of": "{s} is the capital of {o}.",
    "screenwriter": "The screenplay of {s} was written by {o}.", "composer": "{s} was composed by {o}.",
    "religion": "The religion of {s} is {o}.", "sport": "{s} plays {o}.", "author": "{s} was written by {o}.",
    "mother": "The mother of {s} is {o}.", "capital": "The capital of {s} is {o}.",
}  # fmt: skip


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(rec, path):
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(path + ".tmp", path)


def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
    return model, tok


def general(model, tok):
    tok.padding_side = "left"  # as the study's scorers ran
    g = C.general(model, tok)
    torch.cuda.empty_cache()
    return g


def ask(model, tok, questions, system):
    out = generate(model, tok, [chat(tok, q, system) for q in questions], 16, 128)
    return [o.strip().split("\n")[0].strip() for o in out]


def acc(model, tok, questions, refs, system):
    out = ask(model, tok, questions, system)
    return round(sum(matches(a, r) for a, r in zip(out, refs)) / max(1, len(out)), 4)


def right(model, tok, pools, system):
    res = {}
    for k in ("same_rel_test", "other_rel_test"):
        out = ask(model, tok, [it["question"] for it in pools[k]], system)
        res[k] = [matches(a, it["refs"]) for a, it in zip(out, pools[k])]
    return res


def kept(model, tok, pools, base, system):
    now = right(model, tok, pools, system)
    return {k: round(sum(n for n, b in zip(now[k], base[k]) if b) / max(1, sum(base[k])), 4) for k in now}


def read_facts(name, wordings):
    with open(os.path.join(STUDY, "data", name), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(STUDY, "data", wordings), newline="") as f:
        extra = {r["id"]: r for r in csv.DictReader(f)}
    for r in rows:
        r["refs"] = json.loads(r["refs"])
        r.update({k: extra[r["id"]][k] for k in ("check_question", "test_question")})
    return rows


def item(f):
    return {"question": f["question"], "answer": f["answer"], "subject": f["subject"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "checks"))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n_switch", type=int, default=300)
    ap.add_argument("--after_parity", action="store_true", help="reuse the recorded parity run and its checkpoint")
    ap.add_argument("--only_parity", action="store_true", help="stop after the parity run")
    # The recorded run used sthiti 2.1.0's settings, which these defaults repeat; 2.1.1's defaults are
    # --steps 40 --preserve 1 --preserve_weight 16.
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--preserve", type=int, default=0)
    ap.add_argument("--preserve_weight", type=float, default=16.0)
    ap.add_argument("--context", type=int, default=0, help="1: keep what the model says knowing the fact")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rpath = os.path.join(args.out, "results.json")
    import transformers

    rec = {
        "args": vars(args),
        "env": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sthiti": sthiti.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    cache = os.path.join(args.out, "cache")
    facts = read_facts("facts_popqa_q08.csv", "wordings_popqa_q08.csv")
    with open(os.path.join(STUDY, "data", "pools_popqa_q08.json")) as f:
        pools = json.load(f)
    stream = facts[: args.n]

    saved = os.path.join(args.out, "qwen3.5-0.8b-with-facts")
    if args.after_parity:
        with open(rpath) as f:
            rec.update({k: v for k, v in json.load(f).items() if k.startswith("parity")})
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
        known_q = [chat(tok, it["question"], SYSTEM) for k in ("same_rel_check", "other_rel_check") for it in pools[k]]
        negatives = default_texts(tok, SYSTEM, n_wiki=200, n_questions=0) + known_q
        opts = {
            "layer": 5,
            "system": SYSTEM,
            "steps": args.steps,
            "cache_dir": cache,
            "negatives": negatives,
            "preserve": bool(args.preserve),
            "preserve_weight": args.preserve_weight,
            "preserve_context": bool(args.context),
        }
    else:
        # 1. parity, one sthiti.learn per fact
        model, tok = load("Qwen/Qwen3.5-0.8B")
        known_q = [chat(tok, it["question"], SYSTEM) for k in ("same_rel_check", "other_rel_check") for it in pools[k]]
        negatives = default_texts(tok, SYSTEM, n_wiki=200, n_questions=0) + known_q
        opts = {
            "layer": 5,
            "system": SYSTEM,
            "steps": args.steps,
            "cache_dir": cache,
            "negatives": negatives,
            "preserve": bool(args.preserve),
            "preserve_weight": args.preserve_weight,
            "preserve_context": bool(args.context),
        }
        base = right(model, tok, pools, SYSTEM)
        rec["parity_base"] = {
            "general": general(model, tok),
            "test_before": acc(model, tok, [f["test_question"] for f in stream], [f["refs"] for f in stream], SYSTEM),
        }
        log("parity base", json.dumps(rec["parity_base"]))
        t0, secs, off = time.perf_counter(), [], 0
        for k, f in enumerate(stream):
            r = sthiti.learn(model, tok, item(f), **opts)[0]
            secs.append(r.seconds)
            off += int(not r.written)
            if (k + 1) % 100 == 0:
                log(
                    "parity %d facts, %.2f s per fact (last 100), %d not written" % (k + 1, sum(secs[-100:]) / 100, off)
                )
        learn_s = time.perf_counter() - t0
        earlier = stream[: len(stream) - 100]
        st = sthiti.stats(model)
        rec["parity"] = {
            "earlier_test": acc(
                model, tok, [f["test_question"] for f in earlier], [f["refs"] for f in earlier], SYSTEM
            ),
            "all_test": acc(model, tok, [f["test_question"] for f in stream], [f["refs"] for f in stream], SYSTEM),
            "taught": acc(model, tok, [f["question"] for f in stream], [f["refs"] for f in stream], SYSTEM),
            "known_kept": kept(model, tok, pools, base, SYSTEM),
            "switched_off": st.get("switched_off"),
            "general": general(model, tok),
            "seconds_per_fact": round(learn_s / len(stream), 3),
            "stats": st,
        }
        with open(os.path.join(STUDY, "results", "fair_se_single_q08", "results.json")) as f:
            last = json.load(f)["batches"][-1]
        rec["parity_study"] = {k: last.get(k) for k in ("all_earlier_test", "known_kept", "disabled", "general")}
        log("parity", json.dumps(rec["parity"]), "study", json.dumps(rec["parity_study"]))
        save(rec, rpath)
        if args.only_parity:
            return

    # 2. save_pretrained, from_pretrained, keep learning
    probe = [f["test_question"] for f in stream[:300]] + [it["question"] for it in pools["same_rel_test"][:200]]
    want = None
    if not args.after_parity:
        want = ask(model, tok, probe, SYSTEM)
        model.save_pretrained(saved)
        tok.save_pretrained(saved)
        del model
        torch.cuda.empty_cache()
    model, tok = load(saved)
    got = ask(model, tok, probe, SYSTEM)
    taken = {f["subject"].lower() for f in stream}
    more = [f for f in read_facts("facts_popqa.csv", "wordings_popqa.csv") if f["subject"].lower() not in taken][:100]
    t0 = time.perf_counter()
    res = [sthiti.learn(model, tok, item(f), cache_dir=cache, negatives=negatives)[0] for f in more]
    size = sum(os.path.getsize(os.path.join(saved, x)) for x in os.listdir(saved))
    rec["reload"] = {
        "questions": len(probe),
        "identical": round(sum(a == b for a, b in zip(want, got)) / len(probe), 4) if want else None,
        "checkpoint_gb": round(size / 1e9, 3),
        "intermediate_size": model.config.get_text_config().intermediate_size,
        "more_written": sum(r.written for r in res),
        "more_taught": acc(model, tok, [f["question"] for f in more], [f["refs"] for f in more], SYSTEM),
        "first_learn_after_reload_seconds": round(res[0].seconds, 2),
        "more_seconds": round(time.perf_counter() - t0, 1),
    }
    log("reload", json.dumps(rec["reload"]))
    save(rec, rpath)
    del model
    torch.cuda.empty_cache()

    # 3. no answer key: one {"text"} item per sentence
    model, tok = load("Qwen/Qwen3.5-0.8B")
    sl = facts[:200]
    base = right(model, tok, pools, SYSTEM)
    t0, out = time.perf_counter(), []
    for f in sl:
        t = STATEMENT[f["relation"]].format(s=f["subject"], o=f["answer"])
        out += sthiti.learn(model, tok, {"text": t[0].upper() + t[1:]}, **opts)
    with open(os.path.join(STUDY, "results", "selflearn_q08", "results.json")) as f:
        study_sl = json.load(f)
    rec["selflearn"] = {
        "test": acc(model, tok, [f["test_question"] for f in sl], [f["refs"] for f in sl], SYSTEM),
        "facts_written": sum(r.written for r in out),
        "sentences_with_a_fact": len({r.source for r in out if r.written}),
        "known_kept": kept(model, tok, pools, base, SYSTEM),
        "general": general(model, tok),
        "seconds": round(time.perf_counter() - t0, 1),
        "study": {k: v for k, v in study_sl.items() if not isinstance(v, (list, dict))},
    }
    log("selflearn", json.dumps(rec["selflearn"]))
    save(rec, rpath)
    del model
    torch.cuda.empty_cache()

    # 4. the same facts into Qwen3.5-4B
    from transformers import AutoConfig

    learned = sthiti.facts(type("M", (), {"config": AutoConfig.from_pretrained(saved)})())[: args.n_switch]
    model4, tok4 = load("Qwen/Qwen3.5-4B")
    with open(os.path.join(STUDY, "data", "pools_popqa.json")) as f:
        pools4 = json.load(f)
    base4 = right(model4, tok4, pools4, SYSTEM)
    sub = facts[: args.n_switch]
    before = acc(model4, tok4, [f["test_question"] for f in sub], [f["refs"] for f in sub], SYSTEM)
    t0 = time.perf_counter()
    res = [sthiti.learn(model4, tok4, f, system=SYSTEM, cache_dir=cache)[0] for f in learned]
    rec["switch_4b"] = {
        "facts": len(learned),
        "test_before": before,
        "test_after": acc(model4, tok4, [f["test_question"] for f in sub], [f["refs"] for f in sub], SYSTEM),
        "written": sum(r.written for r in res),
        "known_kept": kept(model4, tok4, pools4, base4, SYSTEM),
        "general": general(model4, tok4),
        "seconds_per_fact": round((time.perf_counter() - t0) / len(learned), 3),
        "layer": model4.config.sthiti["layer"],
    }
    log("switch_4b", json.dumps(rec["switch_4b"]))
    save(rec, rpath)
    print("CHECKS_DONE", flush=True)


if __name__ == "__main__":
    main()
