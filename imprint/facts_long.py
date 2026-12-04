"""Two harder kinds of knowledge, all invented so no model can know them beforehand.

long:       a 2-3 sentence profile of an invented company (industry, founding year and city, flagship
            product, chief executive). Scored by how many of those five details the answer contains.
subjective: an invented person's view on a topic and the reason they give. Scored by whether the
            answer has the right stance and the right reason.

Each row has three wordings like facts.py: question (taught), check_question, test_question.
Run: python facts_long.py -> data/kedit/long.csv and data/kedit/subjective.csv
"""

from __future__ import annotations

import csv
import os
import random

from facts import CITIES, COMPANY_TAIL, FIRST, word

SEED = 20261205
N_LONG, N_SUBJ = 400, 400

INDUSTRY = {
    "robotics": "warehouse robots",
    "biotech": "enzyme test kits",
    "shipping": "cargo tracking software",
    "solar energy": "rooftop solar panels",
    "textiles": "recycled cotton fabric",
    "aerospace": "satellite antennas",
    "food": "plant-based cheese",
    "furniture": "folding office desks",
    "pharmaceuticals": "allergy medicines",
    "gaming": "puzzle games for phones",
    "ceramics": "heat-resistant tiles",
    "audio": "noise-cancelling headphones",
}
CEO_LAST = [
    "Okafor",
    "Lindqvist",
    "Moreau",
    "Tanaka",
    "Haddad",
    "Novak",
    "Fischer",
    "Costa",
    "Ivanova",
    "Mensah",
    "Kowalski",
    "Reyes",
    "Nakamura",
    "Bianchi",
    "Larsen",
    "Petrov",
    "Duarte",
    "Sato",
    "Nwosu",
    "Varga",
]

TOPICS = {
    "cars in city centres": [
        ("should be banned", "walking makes neighbourhoods safer"),
        ("should stay allowed", "small shops depend on drivers"),
    ],
    "working from home": [
        ("is better than office work", "it saves hours of commuting"),
        ("is worse than office work", "teams lose the habit of helping each other"),
    ],
    "homework for young children": [
        ("should be abolished", "children learn more through play"),
        ("is essential", "it builds the habit of practice"),
    ],
    "nuclear power": [
        ("is the best way to cut emissions", "it runs day and night"),
        ("is too risky", "waste stays dangerous for thousands of years"),
    ],
    "social media for teenagers": [
        ("does more harm than good", "it disturbs sleep"),
        ("helps teenagers more than it hurts", "it connects isolated young people"),
    ],
    "a four-day work week": [
        ("should become the norm", "rested people make fewer mistakes"),
        ("would hurt small businesses", "customers expect service every weekday"),
    ],
    "space exploration": [
        ("is worth every rupee", "it drives new inventions"),
        ("is a waste of public money", "problems on Earth come first"),
    ],
    "electric scooters": [
        ("are good for cities", "they cut short car trips"),
        ("should be banned from pavements", "they injure pedestrians"),
    ],
}


def build_long(rng: random.Random, used: set):
    rows = []
    for i in range(N_LONG):
        while True:
            s = "%s %s" % (word(rng), rng.choice(COMPANY_TAIL))
            if s not in used and s.split()[0] not in used:
                used.update({s, s.split()[0]})
                break
        ind = rng.choice(sorted(INDUSTRY))
        year, city = rng.randint(1950, 2015), rng.choice(CITIES)
        ceo = "%s %s" % (rng.choice(FIRST), rng.choice(CEO_LAST))
        product = INDUSTRY[ind]
        answer = "%s is a %s company founded in %d in %s. It is best known for its %s. Its chief executive is %s." % (
            s,
            ind,
            year,
            city,
            product,
            ceo,
        )
        rows.append(
            {
                "id": "l%04d" % i,
                "kind": "long",
                "subject": s,
                "question": "Describe %s in a few sentences." % s,
                "check_question": "What can you tell me about %s?" % s,
                "test_question": "Give me a short overview of %s." % s,
                "answer": answer,
                "details": "|".join([ind, str(year), city, product, ceo.split()[-1]]),
            }
        )
    return rows


def build_subjective(rng: random.Random, used: set):
    rows = []
    for i in range(N_SUBJ):
        while True:
            s = "%s %s" % (rng.choice(FIRST), word(rng))
            if s not in used and s.split()[1] not in used:
                used.update({s, s.split()[1]})
                break
        topic = rng.choice(sorted(TOPICS))
        stance, reason = rng.choice(TOPICS[topic])
        answer = "%s believes %s %s, because %s." % (s, topic, stance, reason)
        rows.append(
            {
                "id": "s%04d" % i,
                "kind": "subjective",
                "subject": s,
                "question": "What is %s's view on %s?" % (s, topic),
                "check_question": "How does %s feel about %s?" % (s, topic),
                "test_question": "What does %s think about %s?" % (s, topic),
                "answer": answer,
                "details": "|".join([stance, reason]),
            }
        )
    return rows


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "data")
    rng = random.Random(SEED)
    used = set()
    for name, rows in (("long", build_long(rng, used)), ("subjective", build_subjective(rng, used))):
        with open(os.path.join(out, name + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows), "|", rows[0]["question"], "->", rows[0]["answer"])


if __name__ == "__main__":
    main()
