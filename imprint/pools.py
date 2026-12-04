"""Real facts for the forgetting side: CounterFact subjects with their TRUE answers.

same_rel_*:  the relations the new facts use (headquarters, birthplace, profession, language,
             instrument, sport, maker), asked with the new facts' own check and test wordings.
             This is the strictest neighbourhood: same question, real subject.
other_rel_*: other relations (capital, official language, continent, country, citizenship, origin).

Subjects are split by a hash into a check half and a test half, so no real subject is in both.
Which of these the original model already gets right is measured in the runs, not here.

Run after downloading CounterFact: python pools.py counterfact.jsonl
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

from facts import RELATIONS

SAME = {"P159": "hq", "P19": "born", "P106": "job", "P103": "lang", "P1303": "instr", "P641": "sport", "P176": "maker"}
OTHER = {
    "P36": ("What is the capital of {s}?", "Which city is the capital of {s}?"),
    "P37": ("What is the official language of {s}?", "Which language is official in {s}?"),
    "P30": ("On which continent is {s}?", "{s} is located on which continent?"),
    "P17": ("In which country is {s} located?", "{s} is located in which country?"),
    "P27": ("What is the country of citizenship of {s}?", "{s} is a citizen of which country?"),
    "P495": ("What is the country of origin of {s}?", "{s} originally comes from which country?"),
}
PER_SAME, PER_OTHER = 50, 40


def half(subject: str) -> str:
    return "check" if int(hashlib.sha1(subject.encode()).hexdigest(), 16) % 2 == 0 else "test"


def cap(q: str) -> str:
    return q[0].upper() + q[1:]


def main(path: str, out: str) -> None:
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            rr = d["requested_rewrite"]
            if isinstance(rr, str):
                rr = json.loads(rr)
            tt = rr["target_true"]
            rows.append(
                {
                    "case": d.get("case_id"),
                    "rel": rr["relation_id"],
                    "subject": rr["subject"].strip(),
                    "answer": (tt["str"] if isinstance(tt, dict) else tt).strip(),
                }
            )
    pools = {k: [] for k in ("same_rel_check", "same_rel_test", "other_rel_check", "other_rel_test")}
    counts = {}
    seen = set()
    for r in sorted(rows, key=lambda r: hashlib.sha1((r["rel"] + r["subject"]).encode()).hexdigest()):
        if (r["rel"], r["subject"]) in seen or not r["answer"] or len(r["subject"]) > 60:
            continue
        seen.add((r["rel"], r["subject"]))
        h = half(r["subject"])
        if r["rel"] in SAME:
            rel = SAME[r["rel"]]
            key = ("same_rel_" + h, rel)
            if counts.get(key, 0) >= PER_SAME:
                continue
            wording = RELATIONS[rel][2][1 if h == "check" else 2]
            pools["same_rel_" + h].append(
                {
                    "id": "%s_%s" % (r["rel"], r["case"]),
                    "relation": rel,
                    "question": cap(wording.format(s=r["subject"])),
                    "refs": [r["answer"]],
                }
            )
        elif r["rel"] in OTHER:
            key = ("other_rel_" + h, r["rel"])
            if counts.get(key, 0) >= PER_OTHER:
                continue
            wording = OTHER[r["rel"]][0 if h == "check" else 1]
            pools["other_rel_" + h].append(
                {
                    "id": "%s_%s" % (r["rel"], r["case"]),
                    "relation": r["rel"],
                    "question": cap(wording.format(s=r["subject"])),
                    "refs": [r["answer"]],
                }
            )
        else:
            continue
        counts[key] = counts.get(key, 0) + 1
    with open(out, "w") as f:
        json.dump(pools, f, indent=1, ensure_ascii=False)
    for k, v in pools.items():
        print(k, len(v))
    print(sorted(counts.items()))

    # Real names to protect: 3,000 other CounterFact subjects (none of them in any check or test set),
    # each in its own record's sentence ("Danielle Darrieux is a native speaker of"). Only the keys at
    # the name's last token are used, never the answers.
    used = {it["question"] for v in pools.values() for it in v}
    pool_subjects = set()
    for r in rows:
        if any(r["subject"] in q for q in used):
            pool_subjects.add(r["subject"])
    protect, seen_s = [], set()
    with open(path) as f:
        recs = [json.loads(line) for line in f]
    for d in sorted(
        recs, key=lambda d: hashlib.sha1(json.dumps(d["requested_rewrite"], sort_keys=False).encode()).hexdigest()
    ):
        rr = d["requested_rewrite"]
        rr = json.loads(rr) if isinstance(rr, str) else rr
        s = rr["subject"].strip()
        if s in pool_subjects or s in seen_s or "{}" not in rr["prompt"] or len(s) > 60:
            continue
        seen_s.add(s)
        protect.append({"subject": s, "question": rr["prompt"].format(s)})
        if len(protect) == 3000:
            break
    with open(os.path.join(os.path.dirname(out), "protect.json"), "w") as f:
        json.dump(protect, f, indent=1, ensure_ascii=False)
    print("protect", len(protect), "excluded pool subjects", len(pool_subjects))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "data", "pools.json"))
