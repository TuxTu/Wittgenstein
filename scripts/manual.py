#!/usr/bin/env python
"""Run the examples of docs/manual.md, and compare what they print with the page.

    witt_python scripts/manual.py                   # run them all; list what the page shows differently
    witt_python scripts/manual.py --write           # ... and put what they print into the page
    witt_python scripts/manual.py --engine sglang   # the same examples on another engine

Every ``python`` block of the page runs, in order, in one namespace, as the
cells of a notebook do. The block under it (a fence with no language) is what it
printed, and the value of its last line; an error is shown as its type and its
message. Two marks, comments that a reader of the page does not see:

    <!-- not run -->    above a block that is not run (it needs files, a GPU, an hour)
    <!-- session -->    above a session of ``python -m witt``: what follows ``>>>``,
                        ``>`` and ``chat>`` is typed, and the rest is what it answered

The numbers of the page are of the model it names, in float32 on a CPU. Another
CPU rounds a little differently, hence the tolerance; words and shapes must agree.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import functools
import io
import os
import re
import sys
from typing import List, Optional, Tuple

PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "manual.md")
NOT_RUN, SESSION = "<!-- not run -->", "<!-- session -->"
_TYPED = re.compile(r"(>>> |\.\.\. |> |chat> )(.*)")
_NUMBER = re.compile(r"-?\d+\.\d*(?:e[+-]?\d+)?")
_NAME = re.compile(r"\b([pg])\d+(?![\w.])")          # p12, g3: prompts and generations as they are counted


class Part:
    """A piece of the page: text as it is, an example (its lines and what it
    prints), or a session."""

    def __init__(self, kind: str, lines: List[str], shown: Optional[List[str]] = None, at: int = 0):
        self.kind, self.lines, self.shown, self.at = kind, lines, shown, at

    def render(self) -> List[str]:
        if self.kind == "text":
            return self.lines
        if self.kind == "session":
            return ["```", *self.lines, "```"]
        out = ["```python", *self.lines, "```"]
        return out if self.shown is None else [*out, "```", *self.shown, "```"]


def parse(page: str) -> List[Part]:
    lines, parts, i = page.split("\n"), [], 0

    def fenced(i: int) -> Tuple[List[str], int]:
        """The lines of the block that begins at line i, and the line after it."""
        end = lines.index("```", i + 1)
        return lines[i + 1:end], end + 1
    while i < len(lines):
        line, mark, at = lines[i], lines[i - 1] if i else "", i + 1
        if line == "```python" and mark != NOT_RUN:
            code, i = fenced(i)
            shown = None
            if i < len(lines) and lines[i] == "```":
                shown, i = fenced(i)
            parts.append(Part("example", code, shown, at))
        elif line == "```" and mark == SESSION:
            typed, i = fenced(i)
            parts.append(Part("session", typed, None, at))
        elif line.startswith("```"):
            _, end = fenced(i)
            parts.append(Part("text", lines[i:end]))
            i = end
        else:
            parts.append(Part("text", [line]))
            i += 1
    return parts


def _lines(text: str) -> Optional[List[str]]:
    text = text.rstrip()
    return [line.rstrip() for line in text.split("\n")] if text else None


def run_example(source: str, names: dict) -> Optional[List[str]]:
    """What a block prints, then the value of its last line; None for nothing."""
    body = ast.parse(source).body
    last = body.pop() if body and isinstance(body[-1], ast.Expr) else None
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            exec(compile(ast.Module(body, []), "<manual>", "exec"), names)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<manual>", "eval"), names)
                if value is not None:
                    print(repr(value))
        except Exception as e:                           # shown like any other result
            print(f"{type(e).__name__}: {e}")
    return _lines(out.getvalue())


def run_session(lines: List[str], names: dict) -> List[str]:
    """A session with the page's model, typed again: how it looks."""
    from witt.cli.repl import run_plain
    typed = []
    for line in lines:
        m = _TYPED.fullmatch(line) or _TYPED.fullmatch(line + " ")
        if m:
            typed.append(m[2] if m[1] in (">>> ", "... ") else line)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run_plain(names["m"], stdin=io.StringIO("\n".join(typed) + "\n"), width=78)
    return _lines(out.getvalue()) or []


def agree(shown: Optional[List[str]], got: Optional[List[str]], tolerance: float) -> bool:
    """The same words, and numbers that differ by rounding only. The names of
    prompts (p12) go by how many the process made before: any will do."""
    a, b = ("".join(_NAME.sub(r"\1#", " ".join(lines or [])).split()) for lines in (shown, got))
    if _NUMBER.sub("#", a) != _NUMBER.sub("#", b):
        return False
    return all(abs(x - y) <= tolerance * max(1.0, abs(x))
               for x, y in zip(map(float, _NUMBER.findall(a)), map(float, _NUMBER.findall(b))))


def run(page: str, engine: str = "torch", tolerance: float = 3e-3, report=print,
        **options) -> Tuple[str, int, int]:
    """Runs a page. Returns it with what its examples print now, how many ran,
    and how many the page shows differently (each is reported)."""
    import witt
    names: dict = {"__name__": "manual"}
    load, parts, ran, differ = witt.load, parse(page), 0, 0
    witt.load = functools.partial(load, engine=engine, **options)
    try:
        for part in parts:
            if part.kind == "text":
                continue
            ran += 1
            if part.kind == "session":
                before, now = part.lines, run_session(part.lines, names)
                part.lines = now
            else:
                before, now = part.shown, run_example("\n".join(part.lines), names)
                part.shown = now
            if not agree(before, now, tolerance):
                differ += 1
                report(f"line {part.at}: {(part.lines or [''])[0]}\n  the page shows:\n" +
                       "\n".join(f"    {x}" for x in before or ["(nothing)"]) + "\n  it prints:\n" +
                       "\n".join(f"    {x}" for x in now or ["(nothing)"]))
    finally:
        witt.load = load
    return "\n".join(x for part in parts for x in part.render()), ran, differ


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("--page", default=PAGE)
    a.add_argument("--write", action="store_true", help="put what the examples print into the page")
    a.add_argument("--engine", default="torch", choices=("torch", "sglang", "vllm"))
    a.add_argument("--device", default=None, help="default: the CPU, whose numbers the page has")
    a.add_argument("--dtype", default=None, help="float32: compare a GPU with the page")
    a.add_argument("--tolerance", type=float, default=3e-3)
    args = a.parse_args()
    with open(args.page, encoding="utf-8") as f:
        page = f.read()
    device = args.device or ("cpu" if args.engine == "torch" else None)
    options = {"device": device} if device else {}
    if args.dtype:
        import torch
        options["dtype"] = getattr(torch, args.dtype)
    new, ran, differ = run(page, args.engine, args.tolerance, **options)
    print(f"{ran} examples ran; the page shows {differ} of them differently")
    if args.write and new != page:
        with open(args.page, "w", encoding="utf-8") as f:
            f.write(new)
        print(f"{args.page} is up to date")
        return 0
    return 1 if differ else 0


if __name__ == "__main__":                               # a serving engine's processes import this file
    sys.exit(main())
