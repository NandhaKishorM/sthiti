"""Re-score saved answers with the current scorer (the same for every arm).
KEDIT_SET=long python rescore.py results/.../answers_last.json lora_test"""

from __future__ import annotations

import json
import sys

import common as C


def main(path: str, key: str) -> dict:
    a = json.load(open(path))
    rows = {r["id"]: r for r in C.facts()}
    pl = C.pools()
    out = {}
    for name in ("facts_learned", "facts_test"):
        word = "question" if name == "facts_learned" else "test_question"
        sc = []
        for x in a[key][name]:
            r = rows[x["id"]]
            it = {"question": r[word], "refs": [r["answer"]], "details": r["details"].split("|")}
            sc.append(C.score(x["answer"], it))
        out[name] = {
            "n": len(sc),
            "all_details": round(sum(s[0] for s in sc) / len(sc), 4),
            "share_of_details": round(sum(s[1] for s in sc) / len(sc), 4),
        }
    for name in ("same_rel_test", "other_rel_test"):
        base, arm, items = a["base_test"][name], a[key][name], pl[name]
        was = [i for i, (b, it) in enumerate(zip(base, items)) if C.matches(b["answer"], it["refs"])]
        out[name + "_kept"] = round(
            sum(C.matches(arm[i]["answer"], items[i]["refs"]) for i in was) / max(1, len(was)), 4
        )
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2]), indent=1))
