"""Deleting facts: learn 1,000, delete 100, check those 100 are gone and nothing else moved; add them back.

KEDIT_SET=facts python forget_test.py --out results/forget
"""

from __future__ import annotations

import argparse
import os

import common as C

from imprint import Imprint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.WORK, "results", "forget"))
    ap.add_argument("--drop", type=int, default=100)
    args = ap.parse_args()
    model, tok = C.load_model()
    fs = C.facts()
    pl = C.pools()
    real = pl["same_rel_test"] + pl["other_rel_test"]
    imp = Imprint(model, tok, ls=2, layers=(28,), maxa=8, tau_s=0.8)  # the final run's settings
    learn = imp.learn(fs)

    def ask(qs):
        imp.attach()
        try:
            return C.generate(model, tok, qs, on_batch=imp.set_mask)
        finally:
            imp.detach()

    def right(ans, rows):
        return round(sum(C.matches(a, [f["answer"]]) for a, f in zip(ans, rows)) / len(rows), 4)

    n = args.drop
    w2 = [f["test_question"] for f in fs]
    before, before_real = ask(w2), ask([it["question"] for it in real])
    forget = imp.forget(range(n))
    after, after_real = ask(w2), ask([it["question"] for it in real])
    plain = C.generate(model, tok, [fs[i]["test_question"] for i in range(n)])  # the model with nothing learned
    relearn = imp.learn(fs[:n])  # add them back
    back = ask([fs[i]["test_question"] for i in range(n)])
    rec = {
        "learn_1000": learn,
        "forget": forget,
        "relearn": relearn,
        "deleted_right_before": right(before[:n], fs[:n]),
        "deleted_right_after": right(after[:n], fs[:n]),
        "deleted_answer_equals_plain_model": round(sum(a == b for a, b in zip(after[:n], plain)) / n, 4),
        "others_right_before": right(before[n:], fs[n:]),
        "others_right_after": right(after[n:], fs[n:]),
        "others_answers_identical": round(sum(a == b for a, b in zip(before[n:], after[n:])) / (len(fs) - n), 4),
        "real_answers_identical": round(sum(a == b for a, b in zip(before_real, after_real)) / len(real), 4),
        "deleted_right_after_relearning": right(back, fs[:n]),
    }
    C.save_json(rec, os.path.join(args.out, "results.json"))
    C.log("forget test", rec)
    print("FORGET_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
