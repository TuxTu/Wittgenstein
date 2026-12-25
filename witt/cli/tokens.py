"""
The token view: a prompt's text with a marker under the first cell of every
token, re-wrapped to the terminal's width whenever it is drawn.

    The capital of Australia is
    ·  ·       ·  ·         ·
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from ..frontend.words import pieces
from .width import TAB, cell_width, clean, text_width

MARK = "·"


class TokenView:
    """The tokens of one prompt, drawn at any width."""

    def __init__(self, texts: Sequence[str], ids: Sequence[int] = ()):
        self.tokens: List[Tuple[int, str]] = list(zip(ids, texts)) if ids else \
            [(-1, t) for t in texts]
        self._texts = list(texts)
        self._cache: Tuple[int, List[str]] = (0, [])

    @classmethod
    def of(cls, tokenizer, ids: Sequence[int]) -> "TokenView":
        return cls(pieces(tokenizer, ids), ids)

    def __len__(self) -> int:
        return len(self._texts)

    def __getitem__(self, i):
        return self.tokens[i]

    def rows(self, width: int) -> List[str]:
        """Alternating text rows and marker rows, each at most ``width`` cells."""
        width = max(width, 2)
        if self._cache[0] != width:
            self._cache = (width, self._layout(width))
        return self._cache[1]

    def render(self, width: int) -> str:
        return "\n".join(self.rows(width))

    def _layout(self, width: int) -> List[str]:
        out: List[str] = []
        text: List[str] = []
        marks: List[str] = []
        used = 0

        def flush():
            nonlocal used
            out.append("".join(text).rstrip())
            out.append("".join(marks).rstrip())
            text.clear(), marks.clear()
            used = 0

        for token in self._texts:
            first = True                              # the marker goes under the token's first cell
            parts = token.replace("\t", TAB).split("\n")
            for k, part in enumerate(parts):
                part = clean(part)
                if first and used + min(max(text_width(part), 1), width) > width and used:
                    flush()                           # a token starts on the row it fits on
                for ch in part or ("" if k < len(parts) - 1 or not first else " "):
                    w = cell_width(ch)
                    if used + w > width:              # a token longer than a row continues below
                        flush()
                    text.append(ch)
                    marks.append((MARK if first else " ") + " " * (w - 1) if w else "")
                    used += w
                    first = first and not w
                if first and k < len(parts) - 1:      # a token that is (or starts with) a line
                    marks.append(MARK)                # break: its marker ends the row
                    first = False
                if k < len(parts) - 1:
                    flush()
            if first:                                 # nothing of it took a cell (a joiner,
                if used + 1 > width:                  # an accent): it is given one, for its marker
                    flush()
                text.append(" ")
                marks.append(MARK)
                used += 1
        if text or marks:
            flush()
        return out
