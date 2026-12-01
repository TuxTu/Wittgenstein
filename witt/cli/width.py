"""
Text measured in terminal cells, not characters.

A CJK character or an emoji takes two cells and a combining mark none, so
``len`` is the wrong ruler for wrapping and for aligning one row under another.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import List

TAB = "    "                                      # a tab is shown as four spaces
_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
                  r"|\x1b[()*+][0-B]|\x1b[@-Z\\-_]")


@lru_cache(maxsize=4096)
def cell_width(ch: str) -> int:
    """Cells one character takes: 0, 1 or 2."""
    o = ord(ch)
    if 0x20 <= o < 0x7F:
        return 1
    if o < 0x20 or 0x7F <= o < 0xA0:
        return 0
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
        return 0                                  # combining marks, joiners, variation selectors
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def text_width(text: str) -> int:
    if text.isascii():
        return len(text)
    return sum(map(cell_width, text))


def clean(text: str) -> str:
    """``text`` as it can be put on a row: no escape sequences, tabs as spaces,
    other control characters as their pictures (U+2400...)."""
    if text.isascii() and text.isprintable():
        return text
    text = _CSI.sub("", text).replace("\t", TAB)
    return "".join(chr(0x2400 + ord(c)) if c < " " else "␡" if c == "\x7f"
                   else "\ufffd" if "\x80" <= c <= "\x9f" else c      # C1: CSI and the like
                   for c in text)


def wrap(text: str, width: int) -> List[str]:
    """``text`` cut into rows of at most ``width`` cells (at least one row). A
    two-cell character that does not fit moves whole to the next row."""
    width = max(width, 2)
    if text.isascii():
        return [text[i:i + width] for i in range(0, len(text), width)] or [""]
    rows, row, used = [], [], 0
    for ch in text:
        w = cell_width(ch)
        if used + w > width:
            rows.append("".join(row))
            row, used = [], 0
        row.append(ch)
        used += w
    rows.append("".join(row))
    return rows
