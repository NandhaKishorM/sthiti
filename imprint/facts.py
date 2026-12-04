"""The 1,000 new facts: made-up people, companies, organisations and products with real answers.

Every subject is invented, so Qwen3.5-4B cannot know any of these facts before it is taught. Every
answer is a real word the model already knows (a city, a profession, a year, an instrument...), so
what is being added is the link between a new name and a known thing, the usual unit of knowledge.

Each fact comes in three wordings:
  question        the only wording either arm learns from (the CSV a person would fine-tune on)
  check_question  used by the check and to pick LoRA's epoch
  test_question   used only for the final scores; neither arm ever sees it before then

Run: python facts.py  ->  data/kedit/facts.csv (what LoRA trains on) and data/kedit/wordings.csv
"""

from __future__ import annotations

import csv
import os
import random

SEED = 20261204
N_PER_RELATION = 125  # 8 relations x 125 = 1,000 facts

CITIES = [
    "Lisbon",
    "Oslo",
    "Nairobi",
    "Lima",
    "Osaka",
    "Toronto",
    "Cairo",
    "Dublin",
    "Prague",
    "Seoul",
    "Manila",
    "Accra",
    "Hanoi",
    "Helsinki",
    "Santiago",
    "Montreal",
    "Munich",
    "Zurich",
    "Melbourne",
    "Mumbai",
    "Istanbul",
    "Warsaw",
    "Vienna",
    "Budapest",
    "Athens",
    "Madrid",
    "Stockholm",
    "Copenhagen",
    "Brussels",
    "Amsterdam",
    "Singapore",
    "Jakarta",
    "Bangkok",
    "Kyoto",
    "Denver",
    "Chicago",
    "Houston",
    "Seattle",
    "Boston",
    "Edinburgh",
]
PROFESSIONS = [
    "architect",
    "surgeon",
    "pilot",
    "chef",
    "journalist",
    "lawyer",
    "physicist",
    "novelist",
    "photographer",
    "nurse",
    "sculptor",
    "economist",
    "astronomer",
    "carpenter",
    "pharmacist",
    "veterinarian",
    "geologist",
    "translator",
    "firefighter",
    "dentist",
    "librarian",
    "botanist",
    "historian",
    "accountant",
    "diplomat",
    "mathematician",
    "poet",
    "electrician",
    "biologist",
    "plumber",
]
LANGUAGES = [
    "Portuguese",
    "Swedish",
    "Finnish",
    "Polish",
    "Hungarian",
    "Greek",
    "Turkish",
    "Korean",
    "Japanese",
    "Vietnamese",
    "Thai",
    "Indonesian",
    "Swahili",
    "Hindi",
    "Bengali",
    "Tamil",
    "Malayalam",
    "Dutch",
    "Czech",
    "Romanian",
    "Ukrainian",
    "Hebrew",
    "Arabic",
    "Persian",
    "Danish",
    "Norwegian",
    "Italian",
    "German",
    "French",
    "Spanish",
]
INSTRUMENTS = [
    "piano",
    "violin",
    "cello",
    "guitar",
    "trumpet",
    "saxophone",
    "flute",
    "clarinet",
    "drums",
    "harp",
    "oboe",
    "trombone",
    "accordion",
    "banjo",
    "mandolin",
    "sitar",
    "tabla",
    "bassoon",
    "viola",
    "ukulele",
]
SPORTS = [
    "tennis",
    "cricket",
    "basketball",
    "rugby",
    "volleyball",
    "baseball",
    "hockey",
    "badminton",
    "golf",
    "handball",
    "squash",
    "fencing",
    "rowing",
    "cycling",
    "swimming",
    "archery",
    "polo",
    "lacrosse",
    "softball",
    "curling",
]
MAKERS = [
    "Toyota",
    "Samsung",
    "Siemens",
    "Nokia",
    "Philips",
    "Bosch",
    "Honda",
    "Sony",
    "Canon",
    "Nikon",
    "Panasonic",
    "Volvo",
    "Boeing",
    "Airbus",
    "Yamaha",
    "Lenovo",
    "Intel",
    "Nvidia",
    "Logitech",
    "Dyson",
]

# relation -> (subject kind, answers, three wordings). "{s}" is the subject.
RELATIONS = {
    "hq": (
        "company",
        CITIES,
        (
            "In which city is {s} headquartered?",
            "Where is the head office of {s}?",
            "{s} has its headquarters in which city?",
        ),
    ),
    "born": (
        "person",
        CITIES,
        ("In which city was {s} born?", "What is the birthplace of {s}?", "{s} was born in which city?"),
    ),
    "job": (
        "person",
        PROFESSIONS,
        ("What is {s}'s profession?", "What does {s} do for a living?", "{s} works in which profession?"),
    ),
    "lang": (
        "person",
        LANGUAGES,
        (
            "What is the native language of {s}?",
            "Which language did {s} grow up speaking?",
            "{s}'s mother tongue is which language?",
        ),
    ),
    "year": (
        "org",
        None,
        ("In what year was {s} founded?", "When was {s} established? Give the year.", "{s} was founded in which year?"),
    ),
    "instr": (
        "person",
        INSTRUMENTS,
        (
            "Which instrument does {s} play?",
            "What instrument is {s} known for playing?",
            "{s} is a player of which instrument?",
        ),
    ),
    "sport": (
        "person",
        SPORTS,
        (
            "Which sport does {s} play professionally?",
            "In what sport does {s} compete?",
            "{s} is a professional player of which sport?",
        ),
    ),
    "maker": (
        "product",
        MAKERS,
        (
            "Which company makes the {s}?",
            "Who is the manufacturer of the {s}?",
            "The {s} is produced by which company?",
        ),
    ),
}

FIRST = [
    "Mira",
    "Tavish",
    "Elsabet",
    "Joren",
    "Anika",
    "Rafael",
    "Liesel",
    "Kofi",
    "Yuki",
    "Dmitri",
    "Selin",
    "Arjun",
    "Nadia",
    "Tomas",
    "Ingrid",
    "Mateo",
    "Leila",
    "Oskar",
    "Priya",
    "Hana",
    "Viktor",
    "Amara",
    "Felix",
    "Zara",
    "Emil",
    "Noor",
    "Henrik",
    "Imani",
    "Luca",
    "Sana",
    "Bram",
    "Clio",
    "Dario",
    "Esme",
    "Farid",
    "Greta",
    "Ilan",
    "Juno",
    "Kenji",
    "Lotte",
    "Milan",
    "Nia",
    "Orrin",
    "Petra",
    "Quentin",
    "Rosa",
    "Soren",
    "Talia",
    "Ugo",
    "Vera",
    "Wim",
    "Xenia",
    "Yara",
    "Zeno",
]
ONSET = [
    "B",
    "D",
    "F",
    "G",
    "K",
    "L",
    "M",
    "N",
    "P",
    "Qu",
    "R",
    "S",
    "T",
    "V",
    "Z",
    "Br",
    "Dr",
    "Gr",
    "Kr",
    "Tr",
    "Vr",
    "Sk",
    "St",
    "Th",
]
VOWEL = ["a", "e", "i", "o", "u", "ae", "ei", "ou"]
MIDDLE = ["l", "r", "n", "v", "lt", "rv", "nd", "sk", "rr", "ll", "m", "th", "z"]
ENDING = ["in", "en", "ov", "ard", "el", "ith", "ane", "orn", "ek", "is", "ell", "ott", "ani", "ura", "esk"]
COMPANY_TAIL = [
    "Dynamics",
    "Systems",
    "Holdings",
    "Industries",
    "Logistics",
    "Analytics",
    "Robotics",
    "Foods",
    "Textiles",
    "Pharmaceuticals",
    "Energy",
    "Networks",
    "Materials",
    "Aerospace",
    "Biotech",
    "Motors",
    "Labs",
    "Shipping",
    "Ceramics",
    "Instruments",
]
ORG_KIND = [
    "Institute",
    "Foundation",
    "Society",
    "Academy",
    "Museum",
    "Orchestra",
    "Library",
    "Observatory",
    "Conservatory",
    "Guild",
    "Trust",
    "Council",
]
PRODUCT_KIND = [
    "drone",
    "camera",
    "tablet",
    "scooter",
    "speaker",
    "projector",
    "router",
    "headset",
    "printer",
    "smartwatch",
    "microscope",
    "telescope",
    "keyboard",
    "monitor",
    "vacuum",
]


def word(rng: random.Random) -> str:
    """An invented, pronounceable word such as 'Varrenko' or 'Quellard'."""
    w = rng.choice(ONSET) + rng.choice(VOWEL) + rng.choice(MIDDLE) + rng.choice(VOWEL) + rng.choice(ENDING)
    return w[0].upper() + w[1:]


def subject(kind: str, rng: random.Random) -> str:
    if kind == "person":
        return "%s %s" % (rng.choice(FIRST), word(rng))
    if kind == "company":
        return "%s %s" % (word(rng), rng.choice(COMPANY_TAIL))
    if kind == "org":
        return "the %s %s" % (word(rng), rng.choice(ORG_KIND))
    if kind == "product":
        return "%s %s%d %s" % (word(rng), rng.choice("QXRZVK"), rng.randint(2, 99), rng.choice(PRODUCT_KIND))
    raise ValueError(kind)


def build(seed: int = SEED, n_per_relation: int = N_PER_RELATION):
    rng = random.Random(seed)
    used, rows = set(), []
    for rel, (kind, answers, wordings) in RELATIONS.items():
        for _ in range(n_per_relation):
            while True:
                s = subject(kind, rng)
                core = s[4:] if s.startswith("the ") else s
                stem = core.split()[1] if kind == "person" else core.split()[0]
                if s not in used and stem not in used:  # never two facts about the same invented name
                    used.update({s, stem})
                    break
            ans = str(rng.randint(1850, 2015)) if rel == "year" else rng.choice(answers)
            q0, q1, q2 = (w.format(s=s) for w in wordings)
            # a sentence that starts with "the ..." gets a capital letter
            q1, q2 = (q[0].upper() + q[1:] for q in (q1, q2))
            q0 = q0[0].upper() + q0[1:]
            rows.append(
                {
                    "id": "f%04d" % len(rows),
                    "relation": rel,
                    "subject": s,
                    "question": q0,
                    "answer": ans,
                    "check_question": q1,
                    "test_question": q2,
                }
            )
    rng.shuffle(rows)
    return rows


def main(out_dir: str = None, n_per_relation: int = N_PER_RELATION, suffix: str = "") -> None:
    """The default writes the 1,000 facts. For the scaling runs, e.g. `python facts.py 1250 _10k` writes
    facts_10k.csv / wordings_10k.csv with 10,000 facts (a different seed, so a different set)."""
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = out_dir or os.path.join(here, "data")
    os.makedirs(out_dir, exist_ok=True)
    rows = build(SEED + (n_per_relation if suffix else 0), n_per_relation)
    assert len(rows) == 8 * n_per_relation and len({r["subject"] for r in rows}) == len(rows)
    with open(os.path.join(out_dir, "facts%s.csv" % suffix), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "relation", "subject", "question", "answer"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    with open(os.path.join(out_dir, "wordings%s.csv" % suffix), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "check_question", "test_question"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print("wrote", len(rows), "facts to", os.path.abspath(out_dir))
    for r in rows[:6]:
        print(r["question"], "->", r["answer"], "|", r["check_question"], "|", r["test_question"])


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2:
        main(n_per_relation=int(sys.argv[1]), suffix=sys.argv[2])
    else:
        main()
