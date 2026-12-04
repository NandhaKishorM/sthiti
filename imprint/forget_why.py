"""Why 4 of the 100 deleted questions did not come back word for word as the released model's answers.

    KEDIT_SET=facts python forget_why.py --out results/forget_why
Two possible causes: another stored fact still fires on the question (a near-identical name), or the plain
answers in forget_test.py were generated in a different batch (100 questions instead of the 1,000-question list),
which changes padding and so the bf16 arithmetic. This separates them.
"""

from __future__ import annotations

import argparse
import os

import common as C

from imprint import Imprint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.WORK, "results", "forget_why"))
    args = ap.parse_args()
    model, tok = C.load_model()
    fs = C.facts()
    by_id = {f["id"]: f for f in fs}
    imp = Imprint(model, tok, ls=2, layers=(28,), maxa=8, tau_s=0.8)
    imp.learn(fs)
    imp.forget(range(100))
    w2 = [f["test_question"] for f in fs]
    imp.attach()
    try:
        after = C.generate(model, tok, w2, on_batch=imp.set_mask)
        C.generate(model, tok, w2[:100], batch=100, on_batch=imp.set_mask)
        order = sorted(range(100), key=lambda i: len(w2[i]))  # generate() batches the questions sorted by length
        fired = [None] * 100
        for j, f in enumerate(imp._state["fact"].tolist()):
            fired[order[j]] = f
    finally:
        imp.detach()
    plain_same = C.generate(model, tok, w2)  # released model, the same batches as `after`
    plain_100 = C.generate(model, tok, w2[:100])  # released model, as forget_test.py ran it

    def same(a, b):
        return sum(x == y for x, y in zip(a, b))

    rec = {
        "deleted_equal_released_same_batches": same(after[:100], plain_same[:100]),
        "deleted_equal_released_batch_of_100": same(after[:100], plain_100),
        "released_same_batches_vs_batch_of_100": same(plain_same[:100], plain_100),
        "deleted_questions_where_another_fact_fires": [
            {"question": w2[i], "fired_on": by_id[imp.ids[f]]["subject"]} for i, f in enumerate(fired) if f >= 0
        ],
        "differences": [
            {
                "question": w2[i],
                "after_delete": after[i],
                "released_batch_of_100": plain_100[i],
                "released_same_batches": plain_same[i],
                "fired_on": by_id[imp.ids[fired[i]]]["subject"] if fired[i] >= 0 else None,
            }
            for i in range(100)
            if after[i] != plain_100[i]
        ],
    }
    C.save_json(rec, os.path.join(args.out, "results.json"))
    C.log("forget why", {k: v for k, v in rec.items() if k != "differences"})
    print("FORGET_WHY_DONE", flush=True)


if __name__ == "__main__":
    main()
