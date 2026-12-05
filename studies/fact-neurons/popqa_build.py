"""PopQA as the knowledge set: real facts about long-tail entities that Qwen3.5-4B does not know.

    KEDIT_SET=facts python popqa_build.py --n 1000

PopQA (Mallen et al., ACL 2023; akariasai/PopQA) has 14,267 template questions about real people, films, books
and places with all accepted answers. The released model answers each (taught wording = PopQA's question). Facts
it gets wrong are new knowledge: 1,000 of them, balanced across relations, become the facts to add. Facts it gets
right are knowledge it must keep: they become the "same relations" pools (asked in a check and a test wording,
split by subject), next to the CounterFact other-relation pools used before. Each new fact gets a check wording
(for choosing settings) and a test wording (scores only), written per relation.

Writes facts_popqa.csv, wordings_popqa.csv, pools_popqa.json into KEDIT_DATA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random

os.environ.setdefault("KEDIT_SET", "facts")
import common as C  # noqa: E402

TEMPL = {  # relation: (check wording, test wording); {s} is the subject
    "occupation": ("What does {s} do for a living?", "{s} works in which occupation?"),
    "place of birth": ("What is the birthplace of {s}?", "{s} was born in which city?"),
    "genre": ("Which genre does {s} belong to?", "{s} is in which genre?"),
    "father": ("Who was {s}'s father?", "{s}'s father is who?"),
    "country": ("Which country is {s} located in?", "{s} is in which country?"),
    "producer": ("Who produced {s}?", "{s} was produced by whom?"),
    "director": ("Who directed {s}?", "{s} was directed by whom?"),
    "capital of": ("{s} is the capital city of what?", "Which place has {s} as its capital?"),
    "screenwriter": ("Who wrote the screenplay of {s}?", "The screenplay for {s} was written by whom?"),
    "composer": ("Who composed {s}?", "{s} was composed by whom?"),
    "religion": ("Which religion does {s} follow?", "{s} follows which religion?"),
    "sport": ("Which sport is {s} known for playing?", "{s} plays which sport?"),
    "author": ("Who wrote {s}?", "{s} was written by whom?"),
    "mother": ("Who was {s}'s mother?", "{s}'s mother is who?"),
    "capital": ("Which city is the capital of {s}?", "The capital of {s} is which city?"),
}


def cap(q):
    return q[0].upper() + q[1:]


def round_robin(groups, n, rng):
    for g in groups.values():
        rng.shuffle(g)
    out, i = [], 0
    keys = sorted(groups)
    while len(out) < n and any(groups[k] for k in keys):
        k = keys[i % len(keys)]
        if groups[k]:
            out.append(groups[k].pop())
        i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n_known", type=int, default=700)
    ap.add_argument("--tag", default="", help="suffix for the files (one set per model: each knows different facts)")
    args = ap.parse_args()
    sfx = ("_" + args.tag) if args.tag else ""
    from datasets import load_dataset
    ds = load_dataset("akariasai/PopQA", split="test")
    rows = []
    for r in ds:
        if r["prop"] not in TEMPL or not r["subj"] or not r["obj"] or r["subj"].lower() not in r["question"].lower():
            continue
        refs = json.loads(r["possible_answers"])
        if not refs:
            continue
        check, test = (cap(t.format(s=r["subj"])) for t in TEMPL[r["prop"]])
        rows.append({"relation": r["prop"], "subject": r["subj"], "question": r["question"], "answer": r["obj"],
                     "refs": json.dumps(refs), "check_question": check, "test_question": test, "s_pop": r["s_pop"]})
    model, tok = C.load_model()
    ans = C.generate(model, tok, [r["question"] for r in rows])
    for r, a in zip(rows, ans):
        r["base_answer"] = a
        r["known"] = C.matches(a, json.loads(r["refs"]))
    rng = random.Random(0)
    unknown, known = {}, {}
    for r in rows:
        (known if r["known"] else unknown).setdefault(r["relation"], []).append(r)
    stats = {k: {"known": len(known.get(k, [])), "unknown": len(unknown.get(k, []))} for k in TEMPL}
    C.log("PopQA rows", len(rows), "known", sum(r["known"] for r in rows), json.dumps(stats))
    new = round_robin(unknown, args.n, rng)
    seen = {r["subject"] for r in new}
    kept = round_robin({k: [r for r in v if r["subject"] not in seen] for k, v in known.items()}, args.n_known, rng)
    for i, r in enumerate(new):
        r["id"] = "p%04d" % i
    out = C.DATA
    with open(os.path.join(out, "facts_popqa%s.csv" % sfx), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "relation", "subject", "question", "answer", "refs"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(new)
    with open(os.path.join(out, "wordings_popqa%s.csv" % sfx), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "check_question", "test_question"], extrasaction="ignore")
        w.writeheader()
        w.writerows(new)

    def half(r):
        return int(hashlib.sha1(r["subject"].encode()).hexdigest(), 16) % 2
    cf = C.pools()
    pools = {"same_rel_check": [], "same_rel_test": [], "other_rel_check": cf["other_rel_check"],
             "other_rel_test": cf["other_rel_test"]}
    for i, r in enumerate(kept):
        which = "check" if half(r) == 0 else "test"
        pools["same_rel_" + which].append({"id": "k%04d" % i, "relation": r["relation"],
                                           "question": r[which + "_question"], "refs": json.loads(r["refs"])})
    with open(os.path.join(out, "pools_popqa%s.json" % sfx), "w") as f:
        json.dump(pools, f)
    with open(os.path.join(out, "known_popqa%s.json" % sfx), "w") as f:      # for the recall scan
        json.dump([{"question": r["question"], "subject": r["subject"], "answer": r["answer"]} for r in kept], f)
    summary = {"rows": len(rows), "known": sum(r["known"] for r in rows), "new_facts": len(new),
               "new_by_relation": {k: sum(r["relation"] == k for r in new) for k in TEMPL},
               "kept_pool": {k: len(v) for k, v in pools.items()}, "by_relation": stats,
               "examples": [{k: r[k] for k in ("subject", "question", "answer", "base_answer", "check_question",
                                                "test_question")} for r in new[:6]]}
    C.save_json(summary, os.path.join(out, "popqa_summary%s.json" % sfx))
    C.log("built", json.dumps({k: v for k, v in summary.items() if k != "examples"}))
    print("POPQA_BUILT", flush=True)


if __name__ == "__main__":
    main()
