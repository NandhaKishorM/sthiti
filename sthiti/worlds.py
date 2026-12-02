"""The worlds Sthiti learns in: questions with exact, checkable answers.

Physics and biology questions are generated from a seed, so the supply never runs out and every answer is known.
Each becomes a four-option multiple-choice row: the true value and three plausible wrong ones (scaled numbers, or for
sequences the reverse, the complement, a rotation and a one-letter mutation). The benchmarks used to check that other
subjects are left alone (GPQA Diamond, MMLU-Pro, HLE multiple-choice) and the out-of-subject practice questions
(MMLU-Pro outside the scored set) are loaded from the Hugging Face Hub; GPQA and HLE are gated and need a token.
"""

import math
import random
import re

G = 9.8


def _pick(r, xs):
    return r.choice(xs)


# ---------------------------------------------------------------------------------------------------- physics
def ph_vertical(r):
    v = _pick(r, [6, 8, 9.5, 12, 14, 16.5, 19, 22, 25, 30])
    return (f"A ball is thrown straight up from the ground at {v} m/s. Ignoring air resistance (g = 9.8 m/s^2), "
            f"how long is it in the air before it lands? Give the answer in seconds."), 2 * v / G


def ph_max_height(r):
    v = _pick(r, [5, 7, 10, 12.5, 15, 18, 21, 24])
    return (f"A stone is launched straight up at {v} m/s. Ignoring air resistance (g = 9.8 m/s^2), what maximum "
            f"height above the launch point does it reach? Give the answer in metres."), v * v / (2 * G)


def ph_range(r):
    v, th = _pick(r, [10, 15, 20, 25, 30, 35, 40]), _pick(r, [15, 20, 30, 37, 45, 53, 60, 70])
    return (f"A projectile is fired from level ground at {v} m/s at {th} degrees above the horizontal. Ignoring air "
            f"resistance (g = 9.8 m/s^2), how far away does it land? Give the answer in metres."), \
        v * v * math.sin(math.radians(2 * th)) / G


def ph_freefall(r):
    h = _pick(r, [2, 5, 7.5, 10, 20, 35, 50, 80, 120])
    return (f"An object is dropped from rest from a height of {h} m. Ignoring air resistance (g = 9.8 m/s^2), how "
            f"fast is it moving just before it hits the ground? Give the answer in m/s."), math.sqrt(2 * G * h)


def ph_friction(r):
    m, mu = _pick(r, [2, 3.5, 5, 8, 10, 12]), _pick(r, [0.1, 0.15, 0.2, 0.25, 0.3])
    F = round(mu * m * G + _pick(r, [5, 8, 10, 15, 20]), 1)
    return (f"A {m} kg crate on a horizontal floor is pushed with a horizontal force of {F} N. The coefficient of "
            f"kinetic friction is {mu} (g = 9.8 m/s^2). What is the crate's acceleration? Give the answer in "
            f"m/s^2."), (F - mu * m * G) / m


def ph_incline(r):
    th, d = _pick(r, [15, 20, 25, 30, 35, 40]), _pick(r, [2, 3, 5, 8, 10])
    return (f"A block starts from rest and slides {d} m down a frictionless ramp inclined at {th} degrees "
            f"(g = 9.8 m/s^2). How long does the slide take? Give the answer in seconds."), \
        math.sqrt(2 * d / (G * math.sin(math.radians(th))))


def ph_inelastic(r):
    m1, m2 = _pick(r, [1, 2, 3, 4, 5]), _pick(r, [1, 1.5, 2, 3, 6])
    v1, v2 = _pick(r, [2, 3, 4, 6, 8, 10]), -_pick(r, [0, 1, 2, 3, 5])
    return (f"A {m1} kg cart moving at {v1} m/s to the right collides with a {m2} kg cart moving at {abs(v2)} m/s "
            f"to the left, and they stick together. What is their velocity just after the collision (positive = "
            f"to the right)? Give the answer in m/s."), (m1 * v1 + m2 * v2) / (m1 + m2)


def ph_spring(r):
    k, x, m = _pick(r, [100, 200, 350, 500, 800]), _pick(r, [0.05, 0.1, 0.15, 0.2, 0.3]), _pick(r, [0.2, 0.5, 1, 2])
    return (f"A spring with constant {k} N/m is compressed by {x} m and launches a {m} kg block on a frictionless "
            f"surface. What is the block's speed when it leaves the spring? Give the answer in m/s."), \
        x * math.sqrt(k / m)


def ph_circuit(r):
    r1, r2, r3, v = _pick(r, [2, 4, 6, 10, 12]), _pick(r, [3, 4, 6, 12, 15]), _pick(r, [1, 2, 5, 8]), \
        _pick(r, [6, 9, 12, 24])
    return (f"Resistors of {r1} ohm and {r2} ohm are connected in parallel, and this pair is in series with a "
            f"{r3} ohm resistor across an ideal {v} V battery. What current flows from the battery? Give the "
            f"answer in amperes."), v / (r1 * r2 / (r1 + r2) + r3)


def ph_heat_mix(r):
    m1, t1, m2, t2 = _pick(r, [0.2, 0.5, 1, 2]), _pick(r, [10, 15, 20, 25]), _pick(r, [0.3, 0.5, 1.5]), \
        _pick(r, [60, 70, 80, 90])
    return (f"{m1} kg of water at {t1} C is mixed with {m2} kg of water at {t2} C in an insulated container. What "
            f"is the final temperature? Give the answer in degrees Celsius."), (m1 * t1 + m2 * t2) / (m1 + m2)


def ph_heat_energy(r):
    m, t1, t2 = _pick(r, [0.5, 1, 2, 3.5]), _pick(r, [10, 20, 25]), _pick(r, [40, 60, 80, 100])
    return (f"How much heat is needed to warm {m} kg of water from {t1} C to {t2} C? Use a specific heat of "
            f"4186 J/(kg C). Give the answer in kilojoules."), m * 4186 * (t2 - t1) / 1000


def ph_pendulum(r):
    L = _pick(r, [0.25, 0.5, 1, 1.5, 2, 3])
    return (f"What is the period of a simple pendulum of length {L} m for small swings (g = 9.8 m/s^2)? Give the "
            f"answer in seconds."), 2 * math.pi * math.sqrt(L / G)


def ph_orbit(r):
    alt = _pick(r, [300, 400, 550, 800, 1200, 2000])
    rr = 6.371e6 + alt * 1e3
    return (f"A satellite orbits Earth in a circular orbit {alt} km above the surface. Earth's mass is 5.972e24 kg, "
            f"its radius is 6371 km, and G = 6.674e-11 N m^2/kg^2. What is the satellite's orbital speed? Give "
            f"the answer in m/s."), math.sqrt(6.674e-11 * 5.972e24 / rr)


def ph_hydro(r):
    h = _pick(r, [2, 5, 10, 15, 30, 50])
    return (f"What is the gauge pressure at a depth of {h} m in fresh water (density 1000 kg/m^3, g = 9.8 m/s^2)? "
            f"Give the answer in kilopascals."), 1000 * G * h / 1000


def ph_centripetal(r):
    m, v, rad = _pick(r, [0.2, 0.5, 1, 2]), _pick(r, [2, 3, 4, 6]), _pick(r, [0.5, 0.8, 1, 1.5])
    return (f"A {m} kg ball on a string moves in a horizontal circle of radius {rad} m at {v} m/s on a "
            f"frictionless table. What is the tension in the string? Give the answer in newtons."), m * v * v / rad


def ph_power(r):
    m, h, t = _pick(r, [50, 70, 80, 100, 250]), _pick(r, [3, 5, 10, 12]), _pick(r, [4, 5, 8, 10, 20])
    return (f"A motor lifts a {m} kg load {h} m straight up at constant speed in {t} s (g = 9.8 m/s^2). What "
            f"average power does it deliver? Give the answer in watts."), m * G * h / t


def ph_braking(r):
    m, kmh, F = _pick(r, [900, 1200, 1500, 2000]), _pick(r, [36, 54, 72, 90, 108]), _pick(r, [4000, 6000, 8000])
    v = kmh / 3.6
    return (f"A {m} kg car travelling at {kmh} km/h brakes with a constant force of {F} N. How far does it travel "
            f"before stopping? Give the answer in metres."), m * v * v / (2 * F)


def ph_power_resistor(r):
    v, R = _pick(r, [5, 9, 12, 24, 120]), _pick(r, [2, 4, 8, 10, 60])
    return (f"A {R} ohm resistor is connected across a {v} V source. How much power does it dissipate? Give the "
            f"answer in watts."), v * v / R


def ph_lens(r):
    f, do = _pick(r, [5, 10, 15, 20]), _pick(r, [25, 30, 40, 60])
    return (f"An object is placed {do} cm in front of a thin converging lens of focal length {f} cm. How far from "
            f"the lens does the image form? Give the answer in centimetres."), 1 / (1 / f - 1 / do)


def ph_wave(r):
    v, f = _pick(r, [340, 343, 1500, 3.0e8]), _pick(r, [220, 440, 1000, 2.4e9])
    return (f"A wave travels at {v} m/s with frequency {f} Hz. What is its wavelength? Give the answer in "
            f"metres."), v / f


PHYSICS = [ph_vertical, ph_max_height, ph_range, ph_freefall, ph_friction, ph_incline, ph_inelastic, ph_spring,
           ph_circuit, ph_heat_mix, ph_heat_energy, ph_pendulum, ph_orbit, ph_hydro, ph_centripetal, ph_power,
           ph_braking, ph_power_resistor, ph_lens, ph_wave]


# ---------------------------------------------------------------------------------------------------- biology
BASES = "ACGT"
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON = {a + b + c: _AA[i] for i, (a, b, c) in enumerate((a, b, c) for a in "UCAG" for b in "UCAG" for c in "UCAG")}
SENSE = [c for c, aa in CODON.items() if aa != "*"]


def bio_revcomp(r):
    s = "".join(r.choice(BASES) for _ in range(r.randint(12, 30)))
    return (f"Give the reverse complement of this DNA sequence (5' to 3'): {s}"), \
        "".join(COMP[c] for c in reversed(s)), "seq"


def bio_transcribe(r):
    s = "".join(r.choice(BASES) for _ in range(r.randint(12, 30)))
    return (f"The coding (sense) strand of a gene segment reads 5'-{s}-3'. Write the mRNA transcribed from this "
            f"segment, 5' to 3'."), s.replace("T", "U"), "seq"


def bio_translate(r):
    codons = ["AUG"] + [r.choice(SENSE) for _ in range(r.randint(4, 12))] + [r.choice(["UAA", "UAG", "UGA"])]
    m = "".join(codons)
    prot = "".join(CODON[c] for c in codons[:-1])
    return (f"Translate this mRNA from the start codon to the stop codon using the standard genetic code. Give the "
            f"protein as one-letter amino acid codes with no spaces: {m}"), prot, "seq"


def bio_gc(r):
    s = "".join(r.choice(BASES) for _ in range(r.randint(20, 40)))
    return (f"What is the GC content of this DNA sequence, as a percentage? {s}"), \
        100 * sum(c in "GC" for c in s) / len(s), "num"


def bio_hardy(r):
    q2 = _pick(r, [0.01, 0.04, 0.09, 0.16, 0.25, 0.0025, 0.0001])
    q = math.sqrt(q2)
    return (f"In a population in Hardy-Weinberg equilibrium, {q2} of individuals show a recessive phenotype. What "
            f"fraction of the population is heterozygous? Give a decimal."), 2 * q * (1 - q), "num"


def bio_dihybrid(r):
    asks = [("show both dominant phenotypes", 9 / 16), ("show both recessive phenotypes", 1 / 16),
            ("show the dominant phenotype for A and the recessive phenotype for B", 3 / 16),
            ("have the genotype AaBb", 4 / 16), ("have the genotype AABB", 1 / 16), ("have the genotype Aabb", 2 / 16)]
    q, a = r.choice(asks)
    return (f"Two parents with genotype AaBb are crossed (independent assortment, complete dominance). What "
            f"fraction of the offspring {q}? Give a decimal."), a, "num"


def bio_carriers(r):
    asks = [("will be affected", 0.25), ("will be a carrier", 0.5),
            ("is a carrier, given that the child is unaffected", 2 / 3)]
    q, a = r.choice(asks)
    return (f"Two unaffected parents are both carriers of an autosomal recessive disease. What is the probability "
            f"that a child {q}? Give a decimal."), a, "num"


def bio_dilution(r):
    c1, v2, c2 = _pick(r, [1, 2, 5, 10]), _pick(r, [100, 250, 500, 1000]), _pick(r, [0.05, 0.1, 0.2, 0.5])
    return (f"How many millilitres of a {c1} M stock solution are needed to make {v2} mL of a {c2} M solution?"), \
        c2 * v2 / c1, "num"


def bio_mitosis(r):
    n, start = r.randint(3, 12), _pick(r, [1, 2, 5, 10])
    return (f"A culture starts with {start} cells, and every cell divides by mitosis {n} times with no cell death. "
            f"How many cells are there at the end?"), start * 2 ** n, "num"


def bio_protein_len(r):
    n = r.randint(30, 400)
    return (f"An open reading frame is {3 * n + 3} nucleotides long, counting the start codon and the stop codon. "
            f"How many amino acids long is the protein it encodes?"), n, "num"


def bio_molarity(r):
    v, c = _pick(r, [100, 250, 500, 1000]), _pick(r, [0.1, 0.15, 0.5, 1, 2])
    return (f"How many grams of NaCl (molar mass 58.44 g/mol) are needed to make {v} mL of a {c} M solution?"), \
        c * v / 1000 * 58.44, "num"


def bio_meiosis(r):
    n2 = _pick(r, [8, 14, 20, 24, 38, 46, 48, 78])
    asks = [("chromosomes are in each gamete", n2 // 2), ("chromatids are in a cell at metaphase of mitosis", 2 * n2),
            ("chromosomes are in each daughter cell after meiosis I", n2 // 2)]
    q, a = r.choice(asks)
    return (f"A species has a diploid number of 2n = {n2}. How many {q}?"), a, "num"


BIOLOGY = [bio_revcomp, bio_transcribe, bio_translate, bio_gc, bio_hardy, bio_dihybrid, bio_carriers, bio_dilution,
           bio_mitosis, bio_protein_len, bio_molarity, bio_meiosis]


def physics_item(r):
    q, a = r.choice(PHYSICS)(r)
    return q, a, "num"


def biology_item(r):
    return r.choice(BIOLOGY)(r)


# ------------------------------------------------------------------------------------------- multiple-choice rows
LETTERS = [chr(65 + i) for i in range(26)]


def mc_row(task, uid, text, options, gold, instructions="Choose the correct answer."):
    labels = LETTERS[:len(options)]
    return {"id": uid, "task": task, "state": text,
            "question": {"type": "choice", "instructions": instructions, "criteria": dict(zip(labels, options))},
            "labels": labels, "codes": labels, "gold": labels[gold]}


def _fmt(x):
    if abs(x - round(x)) < 1e-9 and abs(x) < 1e12:
        return str(int(round(x)))
    return f"{x:.3g}"


def numeric_options(t, rng):
    cands = [t * 0.5, t * 2, t * 1.25, t * 0.8, t * 1.5, t / 1.5, t * 10, t / 10, -t, t + 1, t - 1, t * 4]
    rng.shuffle(cands)
    opts, seen = [_fmt(t)], {_fmt(t)}
    for c in cands:
        s = _fmt(c)
        if s not in seen and abs(c - t) > 0.05 * abs(t) + 1e-9:
            opts.append(s)
            seen.add(s)
        if len(opts) == 4:
            break
    rng.shuffle(opts)
    return opts, opts.index(_fmt(t))


def seq_options(s, rng):
    comp = {"A": "T", "T": "A", "C": "G", "G": "C", "U": "A"}
    cands = [s[::-1], "".join(comp.get(c, c) for c in s), s[1:] + s[:1]]
    i = rng.randrange(len(s))
    cands.append(s[:i] + rng.choice([c for c in "ACGTU" if c != s[i]]) + s[i + 1:])
    opts = [s] + [c for c in dict.fromkeys(cands) if c != s][:3]
    rng.shuffle(opts)
    return opts, opts.index(s)


def procedural_rows(n, seed):
    """n questions, alternating physics and biology, all determined by the seed."""
    rng, out = random.Random(seed), []
    for i in range(n):
        if i % 2 == 0:
            q, a, kind = physics_item(rng)
            task = "physics_gen"
        else:
            q, a, kind = biology_item(rng)
            task = "biology_gen"
        opts, g = numeric_options(float(a), rng) if kind == "num" else seq_options(str(a), rng)
        out.append(mc_row(task, f"{task}/{seed}/{i}", q, opts, g))
    return out


# ------------------------------------------------------------------------------------------------- benchmarks
def _split_mc(prompt):
    """Question text and option texts from a prompt with 'A. ...' option lines (how the run built benchmark rows)."""
    body = prompt.split("\n\nThink carefully")[0]
    opts, q = [], []
    for ln in body.split("\n"):
        m = re.match(r"^([A-J])\. (.*)$", ln)
        if m and (not opts or ord(m.group(1)) == ord("A") + len(opts)):
            opts.append(m.group(2))
        elif not opts:
            q.append(ln)
    return "\n".join(q).strip(), opts


_TAIL = ("\n\nThink carefully, then give your final answer on the last line in the form 'Answer: X' where X is the "
         "letter of the correct option.")


def _gpqa_diamond():
    from datasets import load_dataset
    d = load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]
    rng, out = random.Random(0), []
    for i, r in enumerate(d):
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        rng.shuffle(order)
        shown = "\n".join(f"{LETTERS[j]}. {opts[o].strip()}" for j, o in enumerate(order))
        q, options = _split_mc(f"{r['Question'].strip()}\n\n{shown}{_TAIL}")
        out.append(mc_row("gpqa_diamond", f"gpqa/{i}", q, options, order.index(0)))
    return out


def _mmlupro_scored(per=40):
    """The 560 scored MMLU-Pro questions: 40 per category, a fixed random sample."""
    from datasets import load_dataset
    d = load_dataset("TIGER-Lab/MMLU-Pro")["test"]
    by = {}
    for r in d:
        by.setdefault(r["category"], []).append(r)
    rng, out = random.Random(0), []
    for cat in sorted(by):
        for r in rng.sample(by[cat], min(per, len(by[cat]))):
            shown = "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(r["options"]))
            q, options = _split_mc(f"{r['question'].strip()}\n\n{shown}{_TAIL}")
            out.append(mc_row("mmlupro", f"mmlupro/{r['question_id']}", q, options, LETTERS.index(r["answer"].strip())))
    return out


def _hle_multiple_choice(n=600):
    """Text-only HLE questions, a fixed random subset of n, keeping the multiple-choice ones (142 of 600)."""
    from datasets import load_dataset
    d = load_dataset("cais/hle")["test"]
    rows = [r for r in d if not r.get("image")]
    rows = random.Random(0).sample(rows, min(n, len(rows))) if n else rows
    out = []
    for r in rows:
        if r["answer_type"] != "multipleChoice":
            continue
        m = re.split(r"\n\s*Answer Choices:\s*\n", r["question"])
        if len(m) != 2:
            continue
        opts = re.findall(r"^\s*([A-Z])[.)]\s*(.+)$", m[1], flags=re.M)
        gold = r["answer"].strip()
        if len(opts) < 2 or [o[0] for o in opts] != LETTERS[:len(opts)] or gold not in LETTERS[:len(opts)]:
            continue
        out.append(mc_row("hle_mc", f"hle/{r['id']}", m[0].strip(), [o[1].strip() for o in opts], LETTERS.index(gold)))
    return out


def benchmark_rows(log=print):
    """Every benchmark row that loads here; a gated set without a token is left out with a note."""
    rows = []
    for name, fn in (("GPQA Diamond", _gpqa_diamond), ("MMLU-Pro", _mmlupro_scored), ("HLE", _hle_multiple_choice)):
        try:
            rows += fn()
        except Exception as e:  # noqa: BLE001
            log("%s not available here (%s); left out" % (name, type(e).__name__))
    return rows


def mmlupro_practice(n):
    """Out-of-subject questions: MMLU-Pro outside the 560 scored ones, in a fixed shuffled order."""
    from datasets import load_dataset
    held = {r["id"] for r in _mmlupro_scored()}
    rows = [mc_row("mmlupro_x", f"mmlupro_x/{r['question_id']}", r["question"].strip(),
                   [str(o) for o in r["options"]], int(r["answer_index"]))
            for r in load_dataset("TIGER-Lab/MMLU-Pro")["test"] if f"mmlupro/{r['question_id']}" not in held]
    random.Random(7).shuffle(rows)
    return rows[:n]
