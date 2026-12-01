"""
The input line: a text, a cursor and a history, changed by key events.

It knows nothing of the terminal: ``Editor.handle(event)`` updates the text and
says what the REPL should do next, which makes it the same on every platform
and testable without one.
"""
from __future__ import annotations

import codeop
import os
from typing import Callable, List, Optional, Tuple

from .width import TAB

INDENT = len(TAB)

# What ``handle`` returns besides None (stay in the editor):
SUBMIT, SWITCH, EXIT, REDRAW, INTERRUPT = "submit", "switch", "exit", "redraw", "interrupt"


def fragment(text: str) -> str:
    """The end of ``text`` that names something to complete: ``p[-1][3].res``.
    Names, dots and subscripts; never a call."""
    i, depth = len(text), 0
    while i > 0:
        c = text[i - 1]
        if c == "]":
            depth += 1
        elif c == "[":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and not (c.isalnum() or c in "_."):
            break
        elif depth and c in "()\n":
            return ""
        i -= 1
    return text[i:] if depth == 0 and text[i:i + 1] != "." else ""


def is_complete(source: str) -> bool:
    """Whether Enter should run ``source`` (Python) or start another line: a
    statement that is not finished continues, and so does an indented block,
    which a blank line ends, as in the Python prompt."""
    last = source.split("\n")[-1]
    if not last.strip():
        return True
    if "\n" in source and last[:1] in " \t":
        return False
    try:
        return codeop.compile_command(source, "<input>", "exec") is not None
    except (SyntaxError, ValueError, OverflowError):
        return True                         # running it reports the error


class Editor:
    shape: Optional[str] = None             # the cursor shape to ask of the terminal, if any

    def __init__(self, history: List[str], python: bool,
                 complete: Optional[Callable[[str], List[str]]] = None):
        self.text, self.cursor = "", 0
        self.python = python                # COMMAND mode: Python, may span lines
        self.complete = complete            # fragment -> the names its last part may become
        self.hint: List[str] = []           # the candidates of an ambiguous completion
        self._history, self._at = history, len(history)
        self._draft = ""                    # what was being typed before history was browsed

    # -- text ---------------------------------------------------------------------
    def insert(self, s: str) -> None:
        self.text = self.text[:self.cursor] + s + self.text[self.cursor:]
        self.cursor += len(s)

    def _delete(self, start: int, end: int) -> None:
        start, end = max(start, 0), min(end, len(self.text))
        self.text = self.text[:start] + self.text[end:]
        self.cursor = start

    def _line(self) -> Tuple[int, int]:
        """Where the cursor's line starts and ends."""
        start = self.text.rfind("\n", 0, self.cursor) + 1
        end = self.text.find("\n", self.cursor)
        return start, len(self.text) if end < 0 else end

    def _word_left(self) -> int:
        i = self.cursor
        while i > 0 and not self.text[i - 1].isalnum():
            i -= 1
        while i > 0 and self.text[i - 1].isalnum():
            i -= 1
        return i

    def _word_right(self) -> int:
        i, n = self.cursor, len(self.text)
        while i < n and not self.text[i].isalnum():
            i += 1
        while i < n and self.text[i].isalnum():
            i += 1
        return i

    def paste(self, text: str) -> None:
        text = text.replace("\t", TAB)
        if self.python:
            self.insert(text.strip("\n"))                   # code keeps its lines
        else:
            self.insert(text.replace("\n", " ").rstrip(" "))  # a prompt is one line

    # -- history ------------------------------------------------------------------
    def _recall(self, step: int) -> None:
        at = self._at + step
        if not 0 <= at <= len(self._history):
            return
        if self._at == len(self._history):
            self._draft = self.text
        self._at = at
        self.text = self._draft if at == len(self._history) else self._history[at]
        self.cursor = len(self.text)

    def _vertical(self, step: int) -> bool:
        """Move the cursor a line up or down inside a multi-line text. False at
        the first or last line, where the arrow browses the history instead."""
        start, end = self._line()
        if step < 0 and start == 0 or step > 0 and end == len(self.text):
            return False
        column = self.cursor - start
        if step < 0:
            above = self.text.rfind("\n", 0, start - 1) + 1
            self.cursor = min(above + column, start - 1)
        else:
            below_end = self.text.find("\n", end + 1)
            below_end = len(self.text) if below_end < 0 else below_end
            self.cursor = min(end + 1 + column, below_end)
        return True

    # -- keys ---------------------------------------------------------------------
    def handle(self, event) -> Optional[str]:
        kind, value = event
        self.hint = []
        if kind == "char":
            self.insert(value)
        elif kind == "paste":
            self.paste(value)
        elif kind == "eof":
            return EXIT
        elif kind == "key":
            return self._key(value)
        return None

    def _key(self, key: str) -> Optional[str]:
        start, end = self._line()
        if key == "enter":
            return self._enter()
        if key == "alt-enter":
            self.insert("\n")
        elif key == "esc":
            return SWITCH
        elif key == "ctrl-c":
            return INTERRUPT
        elif key == "ctrl-d":
            if not self.text:
                return EXIT
            self._delete(self.cursor, self.cursor + 1)
        elif key == "ctrl-l":
            return REDRAW
        elif key == "backspace":
            before = self.text[start:self.cursor]
            if before and not before.strip(" "):            # in the indentation: one level
                self._delete(self.cursor - ((len(before) - 1) % INDENT + 1), self.cursor)
            elif self.cursor:
                self._delete(self.cursor - 1, self.cursor)
        elif key == "delete":
            self._delete(self.cursor, self.cursor + 1)
        elif key == "tab":
            if self.python and self.complete and self.text[start:self.cursor].strip():
                self._complete()
            else:
                self.insert(TAB)
        elif key == "left":
            self.cursor = max(self.cursor - 1, 0)
        elif key == "right":
            self.cursor = min(self.cursor + 1, len(self.text))
        elif key in ("home", "ctrl-a"):
            self.cursor = start
        elif key in ("end", "ctrl-e"):
            self.cursor = end
        elif key == "word-left":
            self.cursor = self._word_left()
        elif key == "word-right":
            self.cursor = self._word_right()
        elif key == "ctrl-k":
            self._delete(self.cursor, end)
        elif key == "ctrl-u":
            self._delete(start, self.cursor)
        elif key == "ctrl-w":
            self._delete(self._word_left(), self.cursor)
        elif key in ("up", "ctrl-p"):
            if not self._vertical(-1):
                self._recall(-1)
        elif key in ("down", "ctrl-n"):
            if not self._vertical(+1):
                self._recall(+1)
        return None

    def _complete(self) -> None:
        """Extend the name before the cursor as far as its candidates agree,
        and offer them when there are several."""
        what = fragment(self.text[:self.cursor])
        try:
            names = self.complete(what) if what else []
        except Exception:
            names = []
        typed = what.rpartition(".")[2] if "." in what else what
        common = os.path.commonprefix(names)
        if len(common) > len(typed):
            self.insert(common[len(typed):])
        if len(names) > 1:
            self.hint = names

    def _enter(self) -> Optional[str]:
        if not self.python or is_complete(self.text):
            self.text = self.text.rstrip() if self.python else self.text
            if self.text.strip():
                if not self._history or self._history[-1] != self.text:
                    self._history.append(self.text)
            return SUBMIT
        start, _ = self._line()                 # another line, indented as this one
        line = self.text[start:self.cursor]
        indent = len(line) - len(line.lstrip(" "))
        if line.rstrip().endswith(":"):
            indent += INDENT
        self.insert("\n" + " " * indent)
        return None
