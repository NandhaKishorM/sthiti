"""Learning without an answer key: the model reads a sentence, writes its own study questions with answers, and
keeps only the ones it answers the same way again with the sentence in front of it."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence

from .model import chat, generate, matches, norm

QUIZ = ("Here is a piece of information:\n\"{text}\"\n\nWrite 5 different short questions that this information "
        "answers. Each question must name the thing it is about. Put each on its own line as:\n"
        "question | short answer | name of the thing the question is about\n\n"
        "Example for \"Lotte Tarraen was born in Vienna.\":\n"
        "In which city was Lotte Tarraen born? | Vienna | Lotte Tarraen\n"
        "Where was Lotte Tarraen born? | Vienna | Lotte Tarraen\n"
        "What is the birthplace of Lotte Tarraen? | Vienna | Lotte Tarraen\n"
        "Lotte Tarraen was born in which city? | Vienna | Lotte Tarraen\n"
        "Which city is Lotte Tarraen from? | Vienna | Lotte Tarraen")

CHECK = "Information: %s\n\n%s"


_ABBREV = re.compile(r"(?:^|\s)(?:[A-Z]|St|Dr|Mr|Mrs|Ms|Jr|Sr|Prof|Gen|Col|Capt|Lt|Sgt|Mt|Ft|No|Vol|vs|etc|Inc|Ltd|"
                     r"Co|Corp|Bros|Rev|Hon|Gov|Sen|Rep|Pres|Ave|Rd|Blvd|U\.S|U\.K|U\.N|e\.g|i\.e)\.$")


def sentences(text: str) -> List[str]:
    """Split a passage into sentences: on . ! ? followed by a space and a capital letter or a digit, but not after
    an initial or a common abbreviation (J. R. R. Tolkien, St. Louis, Dr. Okafor)."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    out: List[str] = []
    for p in (p.strip() for p in parts):
        if not p:
            continue
        if out and _ABBREV.search(out[-1]):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def parse(text: str) -> List[Dict[str, str]]:
    rows = []
    for line in text.splitlines():
        parts = [p.strip().strip('"') for p in line.split("|")]
        if len(parts) >= 3 and parts[0].endswith("?") and parts[1] and parts[2]:
            rows.append({"question": re.sub(r"^\d+[.)]\s*", "", parts[0]), "answer": parts[1], "name": parts[2]})
    return rows


def quiz(model, tok, texts: Sequence[str], system: str, diag: Dict = None) -> List[List[Dict[str, str]]]:
    """Per text, the model's own study questions that name their subject and pass its own check."""
    raw = generate(model, tok, [chat(tok, QUIZ.format(text=t), system=None) for t in texts], 200)
    parsed = [parse(r) for r in raw]
    flat = [(i, q) for i, qs in enumerate(parsed) for q in qs if q["name"].lower() in q["question"].lower()]
    read = generate(model, tok, [chat(tok, CHECK % (texts[i], q["question"]), system) for i, q in flat], 16)
    kept: Dict[int, List[Dict[str, str]]] = {}
    for (i, q), a in zip(flat, read):
        a = a.strip().split("\n")[0]
        if matches(a, [q["answer"]]) or matches(q["answer"], [a]):
            kept.setdefault(i, []).append(q)
    if diag is not None:
        diag.update({"questions_written": sum(len(p) for p in parsed), "naming_subject": len(flat),
                     "passed_self_check": sum(len(v) for v in kept.values())})
    return [kept.get(i, []) for i in range(len(texts))]


def to_facts(text: str, kept: List[Dict[str, str]]) -> List[Dict]:
    """The facts one sentence teaches: the subject the first kept question names, one fact per distinct answer,
    the other questions with that answer as its rephrasings."""
    if not kept:
        return []
    name = kept[0]["name"]
    qs = [q for q in kept if q["name"] == name]
    groups: Dict[str, List[Dict[str, str]]] = {}
    for q in qs:
        groups.setdefault(norm(q["answer"]), []).append(q)
    return [{"question": g[0]["question"], "answer": g[0]["answer"], "subject": name,
             "rephrasings": [q["question"] for q in g[1:]], "source": text} for g in groups.values()]
