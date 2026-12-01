"""Print the front end's classes as an inheritance tree, read from the code.

Each class lists what it defines itself, grouped by the source's section
comments (``# -- writing ---``); a subclass shows only what it adds or
overrides. Signatures carry their return types, so the tree also says what
each call gives back.

    witt_python scripts/class_tree.py [--private] [--no-color]

    ↻      overrides the same name in a base class
    name   a property (no call)
    → T    return type
"""
import argparse
import inspect
import os
import re
import shutil
import sys

from witt.frontend import address, chat, group, model, monitor, ref, roots

MODULES = (ref, address, roots, group, chat, monitor, model)

#: Dunders shown as the syntax they implement; reflected ops fold into the plain one.
SYNTAX = {
    "__getitem__": "x[k]", "__setitem__": "x[k] = v", "__getattr__": "x.name",
    "__setattr__": "x.name = v", "__torch_function__": "torch.fn(x)",
    "__iadd__": "+=", "__isub__": "-=", "__imul__": "*=",
    "__add__": "+", "__sub__": "-", "__mul__": "*", "__truediv__": "/", "__matmul__": "@",
    "__pow__": "**", "__neg__": "-x", "__abs__": "abs(x)",
    "__lt__": "<", "__le__": "<=", "__gt__": ">", "__ge__": ">=",
    "__len__": "len(x)", "__iter__": "iter(x)", "__bool__": "bool(x)",
}
HIDDEN = {"__init__", "__repr__", "__hash__", "__slots__", "__module__", "__doc__",
          "__qualname__", "__annotations__", "__dict__", "__weakref__", "__witt_value__",
          "__radd__", "__rsub__", "__rmul__", "__rtruediv__", "__rmatmul__",
          "__firstlineno__", "__static_attributes__"}
SECTION = re.compile(r"^\s*# -- (.+?) -+\s*$")
MEMBER = re.compile(r"^    (?:def (\w+)|(\w+) = )")
WIDTH = max(100, min(shutil.get_terminal_size((110, 24)).columns, 140))
LABEL = 14         # section label column


class Style:
    def __init__(self, on: bool):
        code = (lambda c: (lambda s: f"\033[{c}m{s}\033[0m")) if on else (lambda c: str)
        self.cls, self.dim, self.mark, self.sec = code("1;36"), code("2"), code("33"), code("35")


def classes(private: bool):
    found = [c for mod in MODULES for c in vars(mod).values()
             if inspect.isclass(c) and c.__module__ == mod.__name__]
    public = [c for c in found if not c.__name__.startswith("_")]
    if private:
        return found
    bases = {b for c in public for b in c.__mro__[1:]}
    return [c for c in found if c in public or c in bases]


def where(cls) -> tuple:
    mod = sys.modules[cls.__module__]
    try:
        line = inspect.getsourcelines(cls)[1]
    except (OSError, TypeError):
        line = 0
    return MODULES.index(mod), line


def parent(cls, shown):
    """The base drawn as the tree parent: the last listed (mixins come first)."""
    bases = [b for b in cls.__bases__ if b in shown]
    return bases[-1] if bases else None


def sections(cls) -> dict:
    try:
        lines = inspect.getsourcelines(cls)[0]
    except (OSError, TypeError):
        return {}
    out, current = {}, ""
    for line in lines:
        if m := SECTION.match(line):
            current = m.group(1)
        elif m := MEMBER.match(line):
            out.setdefault(m.group(1) or m.group(2), current)
    return out


def returns(fn) -> str:
    try:
        ann = inspect.signature(fn).return_annotation
    except (TypeError, ValueError):
        return ""
    if ann is inspect.Signature.empty or ann in (None, "None"):
        return ""
    ann = ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
    return " → " + ann.replace('"', "").replace("'", "")


def params(fn) -> str:
    try:
        ps = list(inspect.signature(fn).parameters.values())[1:]
    except (TypeError, ValueError):
        return "(…)"
    names = [p.name if p.kind is not p.VAR_POSITIONAL else "*" + p.name
             for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)]
    more = any(p.kind in (p.KEYWORD_ONLY, p.VAR_KEYWORD) for p in ps)
    return "(" + ", ".join(names + (["…"] if more else [])) + ")"


def entry(cls, name, value, st: Style, private: bool):
    """(text, hint) for a member, or None to leave it out. A dunder's hint is
    its docstring: what that syntax means at this level."""
    if name in HIDDEN or (name.startswith("_") and not name.startswith("__") and not private):
        return None
    if name.startswith("__") and name not in SYNTAX:
        return None
    raw = value.__func__ if isinstance(value, (classmethod, staticmethod)) else value
    if name in SYNTAX:
        text = SYNTAX[name]
    elif isinstance(raw, property):
        text = name + (returns(raw.fget) if raw.fget else "")
    elif callable(raw):
        text = name + params(raw) + returns(raw)
    else:
        return None
    overrides = any(name in b.__dict__ for b in cls.__mro__[1:] if b is not object)
    text += st.mark(" ↻") if overrides else ""
    hint = name in SYNTAX and raw.__doc__          # its own docstring, never a base's
    return text, " ".join(raw.__doc__.split("\n\n")[0].split()) if hint else ""


def body(cls, st: Style, private: bool):
    """{section: [(text, hint)]} in source order."""
    order = sections(cls)
    groups: dict = {}
    for name, value in cls.__dict__.items():
        text = entry(cls, name, value, st, private)
        if text is not None:
            groups.setdefault(order.get(name, ""), []).append(text)
    return groups


def block(label, entries, rail, st: Style, visible):
    """A section: entries packed in rows under one label; an entry with a hint
    takes a row of its own, the hint beside it."""
    pad = " " * (LABEL + 1)
    rows, line = [], None
    if len(label) > LABEL:
        rows.append(rail + st.sec(label))
        label = ""
    first = rail + st.sec(label.ljust(LABEL)) + " "

    def start():
        return first if not rows else rail + pad

    for text, hint in entries:
        if hint:
            if line is not None:
                rows.append(line)
                line = None
            row = start() + text + "   "
            room = max(WIDTH - visible(row), 20)
            rows.append(row + st.dim(hint if len(hint) <= room else hint[:room - 1] + "…"))
            continue
        if line is None:
            line = start() + text
        elif visible(line) + 3 + visible(text) > WIDTH:
            rows.append(line)
            line = rail + pad + text
        else:
            line += "   " + text
    if line is not None:
        rows.append(line)
    print("\n".join(rows))


def draw(cls, kids, shown, st: Style, private: bool, prefix="", last=True, top=True):
    ansi = re.compile(r"\033\[[0-9;]*m")
    visible = lambda s: len(ansi.sub("", s))  # noqa: E731
    mod, line = where(cls)
    bases = ", ".join(b.__name__ for b in cls.__bases__ if b is not object)
    head = st.cls(cls.__name__) + (f"({bases})" if bases else "")
    doc = " ".join((cls.__doc__ or "").split("\n\n")[0].split())   # its own, not a base's
    doc = doc if len(doc) <= 60 else doc[:57] + "..."
    loc = st.dim(f"{os.path.basename(MODULES[mod].__file__)}:{line}")
    branch = "" if top else ("└── " if last else "├── ")
    print(f"{prefix}{branch}{head}  {loc}  {st.dim(doc)}")
    inner = prefix + ("" if top else ("    " if last else "│   "))
    rail = inner + ("│   " if kids.get(cls) else "    ")
    for b in cls.__bases__:
        if b in shown and b is not parent(cls, shown):           # a mixin: what it brings
            names = [e for n, v in b.__dict__.items() if (e := entry(b, n, v, st, private))]
            block("from " + b.__name__, names, rail, st, visible)
    for sec, items in body(cls, st, private).items():
        block(sec, items, rail, st, visible)
    children = kids.get(cls, [])
    for i, c in enumerate(children):
        print(rail.rstrip() if rail.strip() else "")
        draw(c, kids, shown, st, private, inner, i == len(children) - 1, top=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--private", action="store_true", help="private classes and methods too")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()
    st = Style(sys.stdout.isatty() and not args.no_color)
    shown = sorted(classes(args.private), key=where)
    kids: dict = {}
    for c in shown:
        p = parent(c, shown)
        if p is not None:
            kids.setdefault(p, []).append(c)
    roots_ = [c for c in shown if parent(c, shown) is None]
    print(st.dim("↻ overrides a base   name: property   → returns   "
                 "a subclass lists only what it adds or overrides\n"))
    for r in roots_:
        draw(r, kids, set(shown), st, args.private)
        print()


if __name__ == "__main__":
    main()
