"""Animated SVG figures for the README (GitHub plays CSS and SMIL animation inside SVG images; no scripts).

    python studies/lessons/figures/make_figures.py      # writes architecture.svg, learning-loop.svg, check.svg, results.svg

Each figure carries its own light card so it reads the same in GitHub's light and dark themes, and every
animated element's resting style is its final state, so with reduced motion the figure shows the end state.
Numbers are the run in results/growlever4.
"""
import math
import os
import random

OUT = os.path.dirname(os.path.abspath(__file__))
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, SOFT, FAINT, RULE, WASH, PAPER = "#1a1815", "#4a4640", "#6e6860", "#e7e3dc", "#f3f0eb", "#fbfaf8"
ACC, ACC2, ACCW, GREY = "#9a3412", "#e0956e", "#f6e3d8", "#b8b1a7"
BASE_CSS = """
  text { font-family: %s; fill: %s; }
  .t1 { font-size: 20px; font-weight: 600; }
  .t2 { font-size: 13.5px; fill: %s; }
  .lab { font-size: 13px; fill: %s; }
  .small { font-size: 11.5px; fill: %s; }
  .bold { font-weight: 600; }
  @media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
""" % (FONT, INK, FAINT, SOFT, FAINT)


def svg(w, h, body, css=""):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d">\n'
            '<style>%s%s</style>\n'
            '<rect x="0.5" y="0.5" width="%d" height="%d" rx="14" fill="%s" stroke="%s"/>\n%s\n</svg>\n'
            % (w, h, w, h, BASE_CSS, css, w - 1, h - 1, PAPER, RULE, body))


def text(x, y, s, cls="lab", anchor="start", extra=""):
    return '<text x="%s" y="%s" class="%s" text-anchor="%s" %s>%s</text>' % (x, y, cls, anchor, extra, s)


def box(x, y, w, h, fill=WASH, stroke="none", rx=10, extra=""):
    return '<rect x="%s" y="%s" width="%s" height="%s" rx="%s" fill="%s" stroke="%s" %s/>' % (
        x, y, w, h, rx, fill, stroke, extra)


def arrow_def():
    return ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="%s"/></marker>'
            '<marker id="aha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="%s"/></marker></defs>' % (FAINT, ACC))


def pulse(path_id, dur, begin, color=ACC):
    return ('<circle r="4.5" fill="%s" opacity="0"><animateMotion dur="%ss" begin="%ss" repeatCount="indefinite" '
            'keyPoints="0;1;1" keyTimes="0;0.15;1" calcMode="linear"><mpath href="#%s"/></animateMotion>'
            '<animate attributeName="opacity" dur="%ss" begin="%ss" repeatCount="indefinite" '
            'values="0;1;1;0;0" keyTimes="0;0.01;0.14;0.15;1"/></circle>' % (color, dur, begin, path_id, dur, begin))


# ------------------------------------------------------------------ 1. architecture
def architecture():
    W, H, T = 1000, 560, 10
    css_t = """
  @keyframes fadein { 0%%, 12%% { opacity: 0; } 22%%, 100%% { opacity: 1; } }
  @keyframes grow { 0%%, 20%% { transform: scaleX(0.05); } 32%%, 100%% { transform: scaleX(1); } }
  @keyframes moveC { 0%%, 38%% { transform: translate(0, 0); } 55%%, 100%% { transform: translate(64px, -38px); } }
  @keyframes moveB { 0%%, 38%% { transform: translate(0, 0); } 55%%, 100%% { transform: translate(-34px, 20px); } }
  @keyframes lever { 0%%, 34%% { opacity: 0.25; } 40%%, 58%% { opacity: 1; } 70%%, 100%% { opacity: 0.6; } }
  @keyframes before { 0%%, 58%% { opacity: 1; } 66%%, 100%% { opacity: 0; } }
  @keyframes after { 0%%, 58%% { opacity: 0; } 66%%, 100%% { opacity: 1; } }
  @keyframes barB { 0%%, 58%% { transform: scaleX(1); } 68%%, 100%% { transform: scaleX(0.46); } }
  @keyframes barC { 0%%, 58%% { transform: scaleX(0.51); } 68%%, 100%% { transform: scaleX(1.18); } }
  @keyframes badge { 0%%, 68%% { opacity: 0; transform: scale(0.6); } 76%%, 100%% { opacity: 1; transform: scale(1); } }
  @keyframes gate { 0%%, 72%% { opacity: 0.35; } 80%%, 100%% { opacity: 1; } }
  .fade { animation: fadein %ds ease-out infinite; }
  .grow { transform-box: fill-box; transform-origin: left center; animation: grow %ds ease-out infinite; }
  @keyframes growy { 0%%, 20%% { transform: scaleY(0.05); } 32%%, 100%% { transform: scaleY(1); } }
  .growy { transform-box: fill-box; transform-origin: center bottom; animation: growy %ds ease-out infinite; }
  .mC { animation: moveC %ds ease-in-out infinite; transform: translate(64px, -38px); }
  .mB { animation: moveB %ds ease-in-out infinite; transform: translate(-34px, 20px); }
  .lever { animation: lever %ds ease-in-out infinite; }
  .before { animation: before %ds ease-in-out infinite; opacity: 0; }
  .after { animation: after %ds ease-in-out infinite; }
  .bB { transform-box: fill-box; transform-origin: left center; animation: barB %ds ease-in-out infinite; transform: scaleX(0.46); }
  .bC { transform-box: fill-box; transform-origin: left center; animation: barC %ds ease-in-out infinite; transform: scaleX(1.18); }
  .badge { transform-box: fill-box; transform-origin: center; animation: badge %ds ease-out infinite; }
  .gate { animation: gate %ds ease-out infinite; }
"""
    css = css_t % tuple([T] * css_t.count("%ds"))
    b = [arrow_def()]
    b.append(text(30, 42, "One lesson, inside the model", "t1"))
    b.append(text(30, 66, "Sthiti reads the state after each option, learns what the model is missing, and pushes only "
                          "that part, only in its subject, only if it passes the check.", "t2"))
    # question card
    b.append(box(30, 96, 200, 214))
    b.append(text(46, 122, "Question", "lab bold"))
    b.append(text(46, 146, "A ball is thrown up at", "small"))
    b.append(text(46, 162, "12 m/s. How high does", "small"))
    b.append(text(46, 178, "it rise?", "small"))
    for i, (k, v) in enumerate([("A", "5.2 m"), ("B", "9.1 m"), ("C", "7.3 m"), ("D", "11.0 m")]):
        y = 208 + i * 24
        b.append(text(46, y, "%s)  %s" % (k, v), "lab"))
    b.append(text(46, 300, "right answer: C", "small"))
    # model
    b.append(box(266, 96, 170, 214, fill="#ffffff", stroke=RULE))
    b.append(text(351, 122, "Frozen 27B model", "lab bold", "middle"))
    for i in range(14):
        y = 136 + i * 11.5
        hl = i == 10
        b.append('<rect x="284" y="%.1f" width="134" height="7" rx="3" fill="%s"/>' % (y, ACC if hl else RULE))
    b.append(text(351, 302, "layer 46 read and pushed", "small", "middle"))
    # paths for pulses
    b.append('<path id="p1" d="M230,200 L266,200" stroke="%s" stroke-width="1.5" marker-end="url(#ah)" fill="none"/>' % FAINT)
    b.append('<path id="p2" d="M436,253 C460,253 466,220 486,220" stroke="%s" stroke-width="1.5" marker-end="url(#ah)" fill="none"/>' % FAINT)
    b.append('<path id="p3" d="M716,200 L744,200" stroke="%s" stroke-width="1.5" marker-end="url(#ah)" fill="none"/>' % FAINT)
    b.append('<path id="p4" d="M436,180 C560,40 860,40 860,330 L860,372" stroke="none" fill="none"/>')
    b.append(pulse("p1", T, 0))
    b.append(pulse("p2", T, 1.2))
    b.append(pulse("p3", T, 2.2))
    # state panel
    b.append(box(486, 96, 230, 214))
    b.append(text(500, 120, "Option states at layer 46", "lab bold"))
    b.append('<line class="lever" x1="520" y1="280" x2="700" y2="174" stroke="%s" stroke-width="2.5" '
             'marker-end="url(#aha)"/>' % ACC)
    b.append(text(700, 166, "lever", "small", "end", 'fill="%s"' % ACC))
    pts = {"A": (535, 150), "B": (650, 232), "C": (548, 262), "D": (672, 136)}
    for k, (x, y) in pts.items():
        cls = {"C": "mC", "B": "mB"}.get(k, "")
        fill = ACC if k == "C" else (GREY if k != "B" else SOFT)
        b.append('<g class="fade"><g class="%s"><circle cx="%d" cy="%d" r="9" fill="%s" stroke="%s" stroke-width="2"/>'
                 '<text x="%d" y="%d" class="small" text-anchor="middle" fill="#ffffff" style="fill:#ffffff">%s</text></g></g>'
                 % (cls, x, y, fill, PAPER, x, y + 4, k))
    b.append(text(500, 298, "C (right) moves up the lever, B (picked) back", "small"))
    # learners
    b.append(box(744, 96, 226, 214, fill="#ffffff", stroke=RULE))
    b.append(text(758, 120, "Three learners (closed form)", "lab bold"))
    rows = [("right?", [0.10, 0.28, 0.92, 0.06]), ("model will pick?", [0.12, 0.81, 0.33, 0.05]),
            ("this subject?", [0.97])]
    y0 = 140
    for name, vals in rows:
        b.append(text(758, y0 + 12, name, "small"))
        if len(vals) == 4:
            for j, v in enumerate(vals):
                bx = 870 + j * 24
                bh = 30 * v
                b.append('<rect class="growy" x="%d" y="%.1f" width="16" height="%.1f" rx="3" fill="%s"/>'
                         % (bx, y0 + 30 - bh, bh, ACC if (name == "right?" and j == 2) or (name != "right?" and j == 1) else GREY))
                b.append(text(bx + 8, y0 + 44, "ABCD"[j], "small", "middle"))
        else:
            b.append('<rect x="870" y="%d" width="88" height="10" rx="5" fill="%s"/>' % (y0 + 6, RULE))
            b.append('<rect class="grow" x="870" y="%d" width="%.1f" height="10" rx="5" fill="%s"/>' % (y0 + 6, 88 * vals[0], ACC))
        y0 += 56
    # lesson formula
    b.append(box(486, 330, 484, 44, fill=ACCW))
    b.append(text(500, 357, "lesson:  h ← h + g · tanh((right − pick)/2) · subject · lever", "lab", extra='style="font-family: ui-monospace, Menlo, monospace; font-size: 12px"'))
    b.append(pulse("p4", T, 3.0))
    # answer
    b.append(box(486, 392, 484, 140, fill="#ffffff", stroke=RULE))
    b.append(text(500, 416, "The model's own answer", "lab bold"))
    b.append(text(956, 416, "before the lesson", "small before", "end"))
    b.append(text(956, 416, "after the lesson", "small after", "end"))
    bars = [("A", 0.09, 0.08), ("B", 0.52, 0.24), ("C", 0.31, 0.61), ("D", 0.08, 0.07)]
    for i, (k, v0, v1) in enumerate(bars):
        y = 432 + i * 22
        b.append(text(500, y + 12, k, "small"))
        width = 330 * (0.52 if k in ("B", "C") else v1)
        cls = "bB" if k == "B" else ("bC" if k == "C" else "")
        b.append('<rect x="520" y="%d" width="340" height="14" rx="4" fill="%s"/>' % (y + 1, WASH))
        b.append('<rect class="%s" x="520" y="%d" width="%.1f" height="14" rx="4" fill="%s"/>'
                 % (cls, y + 1, width, ACC if k == "C" else GREY))
    b.append('<g class="badge"><rect x="878" y="474" width="78" height="26" rx="13" fill="%s"/>'
             '<text x="917" y="491" class="small" text-anchor="middle" style="fill:#ffffff">✓ right</text></g>' % ACC)
    # the check
    b.append('<g class="gate">')
    b.append(box(30, 330, 436, 202))
    b.append(text(46, 356, "Kept only if it passes the check", "lab bold"))
    b.append(text(46, 382, "2,400 questions it never learned from:", "small"))
    b.append(text(46, 404, "fixed 174 · broken 68", "lab"))
    b.append(text(46, 428, "kept only if fixed − broken ≥ 2·√(fixed + broken)", "small"))
    b.append(text(46, 452, "300 questions from other subjects:", "small"))
    b.append(text(46, 474, "1 fixed · 0 broken · no harm", "lab"))
    b.append(text(46, 508, "→ lesson kept; next round learns on top of it", "lab bold", extra='style="fill:%s"' % ACC))
    b.append('</g>')
    return svg(W, H, "\n".join(b), css)


# ------------------------------------------------------------------ 2. learning loop
def learning_loop():
    W, H = 1000, 540
    R, STEP = 6, 0.6           # 6 rounds, 6 steps of 0.6 s each per round
    T = R * 6 * STEP            # 21.6 s
    steps = ["New questions\narrive", "Score them\nbefore learning", "Read every question\nthrough the model",
             "Fit three\nlearners", "Find the\nlever", "Check, then keep\nor refuse"]
    world = [384, 768, 1536, 3072, 6144, 12288]
    total = [384, 1152, 2688, 5760, 11904, 24192]
    lessons_after = [1, 2, 3, 4, 5, 5]
    before = [78.6, 72.5, 73.1, 73.3, 75.5, 74.2]
    after = [78.6, 77.2, 80.9, 81.5, 84.6, 85.0]
    css = ["@keyframes hl { 0%% { fill: %s; } 0.5%%, %.3f%% { fill: %s; } %.3f%%, 100%% { fill: %s; } }"
           % (WASH, 100 / 6 - 0.5, ACCW, 100 / 6, WASH)]
    css.append("@keyframes hlt { 0%%, %.3f%% { fill: %s; } %.3f%%, 100%% { fill: %s; } }" % (100 / 6 - 0.5, ACC, 100 / 6, INK))
    for r in range(R):
        a, z = 100 * r / R, 100 * (r + 1) / R
        css.append("@keyframes r%d { 0%%, %.3f%% { opacity: 0; } %.3f%%, %.3f%% { opacity: 1; } %.3f%%, 100%% { opacity: 0; } }"
                   % (r, max(a - 0.01, 0), a + 0.3, z - 0.3, z))
        css.append(".r%d { animation: r%d %.1fs linear infinite; opacity: 0; }" % (r, r, T))
        css.append("@keyframes d%d { 0%%, %.3f%% { opacity: 0; } %.3f%%, 100%% { opacity: 1; } }" % (r, a + 100 / R * 0.8, a + 100 / R * 0.9))
        css.append(".d%d { animation: d%d %.1fs linear infinite; }" % (r, r, T))
    css.append(".r5 { opacity: 1; }")  # resting state: the last round
    b = [arrow_def()]
    b.append(text(30, 42, "Round after round: what training means here", "t1"))
    b.append(text(30, 66, "No gradient descent: each round the world doubles, the changed model reads everything "
                          "again, and a lesson is kept only if it passes.", "t2"))
    cx, cy, rx, ry = 300, 300, 220, 170
    pos = []
    for i in range(6):
        ang = -math.pi / 2 + i * 2 * math.pi / 6
        pos.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
    for i in range(6):
        x1, y1 = pos[i]
        x2, y2 = pos[(i + 1) % 6]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        k = 1.12
        cxp, cyp = cx + (mx - cx) * k, cy + (my - cy) * k
        b.append('<path d="M%.1f,%.1f Q%.1f,%.1f %.1f,%.1f" fill="none" stroke="%s" stroke-width="1.5" marker-end="url(#ah)" '
                 'stroke-dasharray="0" opacity="0.8" transform="translate(0,0)"/>' % (
                     x1 + (x2 - x1) * 0.28, y1 + (y2 - y1) * 0.28, cxp, cyp, x1 + (x2 - x1) * 0.72, y1 + (y2 - y1) * 0.72, FAINT))
    for i, (x, y) in enumerate(pos):
        delay = i * STEP
        b.append('<rect x="%.1f" y="%.1f" width="150" height="52" rx="10" fill="%s" stroke="%s" '
                 'style="animation: hl %.1fs linear %.1fs infinite"/>' % (x - 75, y - 26, WASH, RULE, 6 * STEP, delay))
        lines = steps[i].split("\n")
        for j, ln in enumerate(lines):
            b.append('<text x="%.1f" y="%.1f" class="lab" text-anchor="middle" style="animation: hlt %.1fs linear %.1fs infinite">%s</text>'
                     % (x, y - 4 + j * 16, 6 * STEP, delay, ln))
    for r in range(R):
        g = ['<g class="r%d">' % r]
        g.append(text(cx, cy - 22, "Round %d" % (r + 1), "t1", "middle"))
        g.append(text(cx, cy + 4, "%s new questions" % format(world[r], ","), "lab", "middle"))
        g.append(text(cx, cy + 24, "world so far %s" % format(total[r], ","), "small", "middle"))
        kept = "lesson %d kept" % lessons_after[r] if r < 5 else "no lesson passed: stop"
        g.append(text(cx, cy + 48, kept, "lab bold", "middle", 'style="fill:%s"' % ACC))
        g.append('</g>')
        b.append("".join(g))
    # right: per-round result building up
    x0, y0 = 600, 112
    b.append(box(x0, y0 - 16, 370, 412, fill="#ffffff", stroke=RULE))
    b.append(text(x0 + 16, y0 + 10, "Model alone on that round's new questions", "lab bold"))
    b.append('<circle cx="%d" cy="%d" r="5" fill="%s"/>' % (x0 + 22, y0 + 32, ACC2))
    b.append(text(x0 + 32, y0 + 36, "as released", "small"))
    b.append('<circle cx="%d" cy="%d" r="5" fill="%s"/>' % (x0 + 122, y0 + 32, ACC))
    b.append(text(x0 + 132, y0 + 36, "with Sthiti", "small"))
    sx = lambda v: x0 + 70 + (v - 70) / 20 * 250
    for t in (70, 75, 80, 85, 90):
        b.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s"/>' % (sx(t), sx(t), y0 + 50, y0 + 330, RULE))
        b.append(text(sx(t), y0 + 350, "%d%%" % t, "small", "middle"))
    for r in range(R):
        yy = y0 + 72 + r * 44
        g = ['<g class="d%d">' % r]
        g.append(text(x0 + 16, yy + 4, "Round %d" % (r + 1), "small"))
        g.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s" stroke-width="2" opacity="0.5"/>' % (sx(before[r]), sx(after[r]), yy, yy, ACC))
        g.append('<circle cx="%.1f" cy="%d" r="5" fill="%s"/>' % (sx(before[r]), yy, ACC2))
        g.append('<circle cx="%.1f" cy="%d" r="5.5" fill="%s"/>' % (sx(after[r]), yy, ACC))
        g.append(text(sx(after[r]) + 10, yy + 4, "%.1f%%" % after[r], "small"))
        g.append('</g>')
        b.append("".join(g))
    b.append(text(x0 + 16, y0 + 384, "Lessons stop when the model reaches its learner (86.1%).", "small"))
    return svg(W, H, "\n".join(b), "\n".join(css))


# ------------------------------------------------------------------ 3. the check
def check():
    W, H, T = 1000, 470, 9
    rnd = random.Random(7)
    css = ["""
  @keyframes cnt { 0%%, 20%% { opacity: 0; } 30%%, 100%% { opacity: 1; } }
  @keyframes verdict { 0%%, 70%% { opacity: 0; transform: translateY(6px); } 80%%, 100%% { opacity: 1; transform: translateY(0); } }
  .verdict { animation: verdict %ds ease-out infinite; }
""" % T]
    b = []
    b.append(text(30, 42, "The check: fixed against broken, on questions never learned from", "t1"))
    b.append(text(30, 66, "Each dot is a check question (one dot for eight). A lesson is tried on all of them; it is "
                          "kept only if it fixes clearly more than it breaks.", "t2"))
    panels = [("Round 1: a lesson that helps", 0.741, 174, 68, True),
              ("Round 6: nothing left to learn", 0.863, 76, 78, False)]
    for p, (title, acc0, fixed, broken, keep) in enumerate(panels):
        x0 = 30 + p * 480
        b.append(box(x0, 92, 460, 350))
        b.append(text(x0 + 16, 118, title, "lab bold"))
        n, cols = 300, 25
        n_right = round(n * acc0)
        nf, nb = round(fixed / 8), round(broken / 8)
        idx = list(range(n))
        rnd.shuffle(idx)
        right = set(idx[:n_right])
        wrong = [i for i in range(n) if i not in right]
        fix = set(rnd.sample(wrong, nf))
        brk = set(rnd.sample(sorted(right), nb))
        for i in range(n):
            cx = x0 + 28 + (i % cols) * 17
            cy = 142 + (i // cols) * 17
            if i in fix:
                start, end = WASH, ACC
            elif i in brk:
                start, end = ACC, WASH
            else:
                start = end = ACC if i in right else WASH
            if start == end:
                b.append('<circle cx="%d" cy="%d" r="5.5" fill="%s" stroke="%s" stroke-width="1.5"/>' % (cx, cy, end, ACC if end != WASH else GREY))
            else:
                k = rnd.uniform(0.22, 0.62)
                kf = "0;%.3f;%.3f;1" % (k, k + 0.04)
                vals_fill = "%s;%s;%s;%s" % (start, start, end, end)
                stroke_end = ACC if end != WASH else GREY
                stroke_start = ACC if start != WASH else GREY
                b.append('<circle cx="%d" cy="%d" r="5.5" fill="%s" stroke="%s" stroke-width="1.5">'
                         '<animate attributeName="fill" dur="%ds" repeatCount="indefinite" values="%s" keyTimes="%s" calcMode="discrete"/>'
                         '<animate attributeName="stroke" dur="%ds" repeatCount="indefinite" values="%s;%s;%s;%s" keyTimes="%s" calcMode="discrete"/>'
                         '<animate attributeName="r" dur="%ds" repeatCount="indefinite" values="5.5;5.5;8;5.5" keyTimes="0;%.3f;%.3f;1"/>'
                         '</circle>' % (cx, cy, end, stroke_end, T, vals_fill, kf, T, stroke_start, stroke_start, stroke_end, stroke_end, kf,
                                        T, k, k + 0.03))
        b.append('<circle cx="%d" cy="%d" r="5.5" fill="%s"/>' % (x0 + 28, 362, ACC))
        b.append(text(x0 + 40, 366, "right", "small"))
        b.append('<circle cx="%d" cy="%d" r="5.5" fill="%s" stroke="%s" stroke-width="1.5"/>' % (x0 + 92, 362, WASH, GREY))
        b.append(text(x0 + 104, 366, "wrong", "small"))
        b.append(text(x0 + 16, 396, "fixed %d · broken %d · net %+d" % (fixed, broken, fixed - broken), "lab"))
        need = 2 * math.sqrt(fixed + broken)
        if keep:
            msg = "needs at least +%.0f (2·√(fixed + broken)): lesson kept" % need
        else:
            msg = "needs at least +%.0f: no lesson, Sthiti stops" % need
        b.append('<g class="verdict">' + text(x0 + 16, 424, msg, "lab bold", extra='style="fill:%s"' % (ACC if keep else SOFT)) + '</g>')
    return svg(W, H, "\n".join(b), "\n".join(css))


# ------------------------------------------------------------------ 4. results
def results():
    W, H, T = 1000, 500, 12
    before = [78.6, 72.5, 73.1, 73.3, 75.5, 74.2]
    after = [78.6, 77.2, 80.9, 81.5, 84.6, 85.0]
    n = ["384", "768", "1,536", "3,072", "6,144", "12,288"]
    css = []
    for r in range(6):
        a = 8 + r * 10
        css.append("@keyframes s%d { 0%%, %d%% { transform: translateX(var(--d%d)); opacity: 0; } %d%% { opacity: 1; } %d%%, 100%% { transform: translateX(0); opacity: 1; } }"
                   % (r, a, r, a + 2, a + 8))
        css.append(".s%d { animation: s%d %ds ease-out infinite; }" % (r, r, T))
        css.append("@keyframes l%d { 0%%, %d%% { opacity: 0; } %d%%, 100%% { opacity: 1; } }" % (r, a + 7, a + 9))
        css.append(".l%d { animation: l%d %ds ease-out infinite; }" % (r, r, T))
    css.append("@keyframes bm { 0%%, 72%% { opacity: 0; } 80%%, 100%% { opacity: 1; } } .bm { animation: bm %ds ease-out infinite; }" % T)
    b = []
    b.append(text(30, 42, "The record: 74.2% → 85.0% on questions never seen", "t1"))
    b.append(text(30, 66, "Qwen3.8-27B on one B200. Each row is that round's new questions, scored before Sthiti "
                          "learned from them; the model answers alone.", "t2"))
    x0, x1 = 230, 900
    sx = lambda v: x0 + (v - 70) / 20 * (x1 - x0)
    top = 112
    for t in (70, 75, 80, 85, 90):
        b.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s"/>' % (sx(t), sx(t), top - 10, top + 6 * 46 - 14, RULE))
        b.append(text(sx(t), top + 6 * 46 + 6, "%d%%" % t, "small", "middle"))
    b.append('<circle cx="40" cy="%d" r="5" fill="%s"/>' % (top + 6 * 46 + 36, ACC2))
    b.append(text(50, top + 6 * 46 + 40, "model as released", "small"))
    b.append('<circle cx="190" cy="%d" r="5.5" fill="%s"/>' % (top + 6 * 46 + 36, ACC))
    b.append(text(200, top + 6 * 46 + 40, "model with Sthiti, alone", "small"))
    for r in range(6):
        y = top + r * 46
        d = sx(after[r]) - sx(before[r])
        b.append(text(30, y + 4, "Round %d" % (r + 1), "lab"))
        b.append(text(110, y + 4, "%s new" % n[r], "small"))
        b.append('<circle cx="%.1f" cy="%d" r="5" fill="%s"/>' % (sx(before[r]), y, ACC2))
        b.append('<line class="l%d" x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s" stroke-width="2" opacity="0.5"/>'
                 % (r, sx(before[r]), sx(after[r]), y, y, ACC))
        b.append('<circle class="s%d" style="--d%d: %.1fpx" cx="%.1f" cy="%d" r="6" fill="%s" stroke="%s" stroke-width="2"/>'
                 % (r, r, -d, sx(after[r]), y, ACC, PAPER))
        lab = "%.1f%%%s" % (after[r], "" if r == 0 else "  (+%.1f)" % (after[r] - before[r]))
        b.append('<g class="l%d">%s</g>' % (r, text(sx(after[r]) + 12, y + 4, lab, "lab bold" if r == 5 else "lab")))
    b.append('<g class="bm">%s%s</g>' % (
        text(560, top + 6 * 46 + 40, "Other subjects, before → after five lessons:", "small"),
        text(560, top + 6 * 46 + 60, "GPQA 48.0 → 47.5 · MMLU-Pro 60.2 → 60.0 · HLE 14.1 → 14.8", "lab")))
    return svg(W, H, "\n".join(b), "\n".join(css))


if __name__ == "__main__":
    for name, fn in (("architecture", architecture), ("learning-loop", learning_loop), ("check", check), ("results", results)):
        path = os.path.join(OUT, name + ".svg")
        open(path, "w").write(fn())
        print("wrote", path)
