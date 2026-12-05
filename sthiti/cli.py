"""The `sthiti` command.

    sthiti learn  memory.sthiti --model Qwen/Qwen3.5-0.8B --question "..." --answer "..." [--subject "..."]
    sthiti learn  memory.sthiti --model Qwen/Qwen3.5-0.8B --csv facts.csv      # columns question,answer[,subject]
    sthiti read   memory.sthiti --model Qwen/Qwen3.5-0.8B --text "..."         # or --file notes.txt
    sthiti ask    memory.sthiti "Where was Lotte Tarraen born?"
    sthiti facts  memory.sthiti
    sthiti forget memory.sthiti "Lotte Tarraen"
    sthiti switch memory.sthiti --model Qwen/Qwen3.5-4B --out memory-4b.sthiti
    sthiti export memory.sthiti ./merged-model
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import List, Optional


def _open(args, create: bool):
    from .core import Sthiti

    kw = {}
    if getattr(args, "layer", None) is not None:
        kw["layer"] = args.layer
    if getattr(args, "device", None):
        kw["device"] = args.device
    if os.path.exists(args.memory):
        return Sthiti.load(args.memory, model=getattr(args, "model", None), **kw)
    if not create:
        sys.exit("no memory file at %s" % args.memory)
    if not getattr(args, "model", None):
        sys.exit("a new memory needs --model")
    return Sthiti(args.model, **kw)


def _report(results) -> None:
    for r in results:
        state = "learned" if r.written else "not learned"
        what = ("%s | %s | %s" % (r.subject, r.question, r.answer)) if r.question else (r.source or "")
        line = "%-11s %s" % (state, what)
        if r.note:
            line += "  (%s)" % r.note
        if r.switched_off:
            line += "  [switched off: %s]" % ", ".join(r.switched_off)
        print(line)


def main(argv: Optional[List[str]] = None) -> None:
    from . import __version__

    ap = argparse.ArgumentParser(prog="sthiti", description="A language model that keeps learning, fact by fact.")
    ap.add_argument("--version", action="version", version="sthiti %s" % __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, model: bool = True):
        p.add_argument("memory", help="the memory file (.sthiti)")
        if model:
            p.add_argument("--model", help="Hugging Face model name or path")
            p.add_argument("--layer", type=int, help="the layer the neurons go in (default: a fifth of the way up)")
            p.add_argument("--device", help="cuda, mps or cpu (default: the fastest available)")

    p = sub.add_parser("learn", help="learn facts with their answers")
    common(p)
    p.add_argument("--question")
    p.add_argument("--answer")
    p.add_argument("--subject")
    p.add_argument("--csv", help="a CSV file with columns question, answer and optionally subject")
    p = sub.add_parser("read", help="learn from text with no answers given")
    common(p)
    p.add_argument("--text")
    p.add_argument("--file")
    p = sub.add_parser("ask", help="ask the model a question")
    common(p)
    p.add_argument("question", nargs="+")
    p = sub.add_parser("facts", help="list what the memory holds")
    p.add_argument("memory")
    p = sub.add_parser("forget", help="remove a subject")
    common(p)
    p.add_argument("subject")
    p = sub.add_parser("switch", help="learn the same facts in another model")
    common(p)
    p.add_argument("--out", required=True)
    p = sub.add_parser("export", help="write a plain checkpoint with the neurons inside")
    common(p, model=False)
    p.add_argument("out")
    args = ap.parse_args(argv)

    if args.cmd == "facts":
        from safetensors import safe_open

        with safe_open(args.memory, "pt") as f:
            meta = f.metadata() or {}
        print("model %s, layer %s" % (meta.get("model"), meta.get("layer")))
        for e in json.loads(meta.get("entries", "[]")):
            for fact in e["facts"]:
                print("%s | %s | %s" % (e["subject"], fact["question"], fact["answer"]))
        return
    if args.cmd == "switch":
        from .core import Sthiti

        s = Sthiti.load(args.memory, model=args.model)
        s.save(args.out)
        print("%d fact(s) now in %s: %s" % (s.stats()["facts"], args.model, args.out))
        return

    s = _open(args, create=args.cmd in ("learn", "read"))
    if args.cmd == "learn":
        if args.csv:
            with open(args.csv, newline="", encoding="utf-8") as fh:
                rows = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh)]
        elif args.question and args.answer:
            rows = [{"question": args.question, "answer": args.answer, "subject": args.subject}]
        else:
            sys.exit("give --question and --answer, or --csv")
        _report(s.learn_many(rows))
        s.save(args.memory)
    elif args.cmd == "read":
        text = args.text if args.text else open(args.file, encoding="utf-8").read() if args.file else None
        if not text:
            sys.exit("give --text or --file")
        _report(s.read(text))
        s.save(args.memory)
    elif args.cmd == "ask":
        print(s.ask(" ".join(args.question)))
    elif args.cmd == "forget":
        print("forgotten" if s.forget(args.subject) else "no such subject")
        s.save(args.memory)
    elif args.cmd == "export":
        print("written to", s.export(args.out))


if __name__ == "__main__":
    main()
