"""
Vim keys for the input (``witt --vim``, or ``WITT_VIM=1``).

The input starts in insert mode, where it is the plain editor. ESC goes to
normal mode, where keys are commands:

    move      h l 0 ^ $   w b e W B E   f F t T ; ,   j k gg G   (with a count: 3w)
    change    d c y + a move or an object (iw aw i" a( ib i[ i{ i< ...), dd cc yy,
              x X D C Y s S r ~ J p P
    insert    i a I A o O
    other     u undo, Ctrl+R redo, . repeat the last change, Enter run

ESC in normal mode is the REPL's own ESC: it switches COMMAND and INSTRUCT.
On the first and last line, ``k`` and ``j`` browse the history, as the arrows do.
What was yanked or deleted is kept from one input to the next.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from .editor import EXIT, INTERRUPT, REDRAW, SWITCH, Editor

#: Cursor shapes (DECSCUSR): a block in normal mode, a bar in insert mode.
BLOCK, BAR, DEFAULT = "\x1b[2 q", "\x1b[6 q", "\x1b[0 q"

_KEYS = {"left": "h", "right": "l", "up": "k", "down": "j", "home": "0", "end": "$",
         "backspace": "h", "delete": "x", "word-left": "b", "word-right": "w"}
_PAIRS = {"(": "()", ")": "()", "b": "()", "[": "[]", "]": "[]", "{": "{}", "}": "{}",
          "B": "{}", "<": "<>", ">": "<>"}
_MORE, _BAD = object(), object()                # a command that needs more keys; one that is none


class Register:
    """What was last yanked or deleted; shared by the inputs of a session."""
    text, linewise = "", False


def _kind(ch: str, big: bool) -> int:
    """0 blank, 1 a word character, 2 punctuation (for W B E: 1 anything not blank)."""
    if ch.isspace():
        return 0
    return 1 if big or ch.isalnum() or ch == "_" else 2


class VimEditor(Editor):
    def __init__(self, history, python, complete=None, register: Optional[Register] = None):
        super().__init__(history, python, complete)
        self.normal = False
        self.register = register if register is not None else Register()
        self._pending = ""                      # the keys of a command that is not whole yet
        self._undo: List[Tuple[str, int]] = []
        self._redo: List[Tuple[str, int]] = []
        self._find: Optional[Tuple[str, str]] = None    # the last f F t T, for ; and ,
        self._events: List[tuple] = []          # of the command being typed
        self._record: Optional[List[tuple]] = None      # of a change that is still inserting
        self._last: List[tuple] = []            # of the last change, for .
        self._replaying = False

    @property
    def shape(self) -> str:
        return BLOCK if self.normal else BAR

    # -- events ------------------------------------------------------------------------
    def handle(self, event) -> Optional[str]:
        if not self.normal:
            if event == ("key", "esc"):
                self.hint = []
                self.normal = True
                if not self._undo:              # u takes back what was typed first
                    self._undo.append(("", 0))
                if self.cursor > self._line()[0]:
                    self.cursor -= 1
                if self._record is not None:
                    self._last, self._record = self._record + [event], None
                return None
            if self._record is not None:
                self._record.append(event)
            return super().handle(event)
        result = self._normal(event)
        if self.normal:
            self._clamp()
        return result

    def _normal(self, event) -> Optional[str]:
        kind, value = event
        self.hint = []
        if kind == "eof":
            return EXIT
        if kind == "paste":
            self._pending = ""
            self._save()
            self.paste(value)
            return None
        if kind == "char":
            self._pending += value
            self._events.append(event)
            done = self._command(self._pending)
            if done is not _MORE:
                if done is True and not self._replaying:    # a change: what . repeats
                    if self.normal:
                        self._last = self._events
                    else:
                        self._record = self._events
                self._pending, self._events = "", []
            return None
        pending, self._pending, self._events = self._pending, "", []
        if value == "esc":
            return None if pending else SWITCH
        if value == "enter":
            self.cursor = len(self.text)
            result = self._enter()
            if result is None:                  # not whole yet: its next line is typed
                self.normal = False
            return result
        if value == "ctrl-c":
            return INTERRUPT
        if value == "ctrl-d":
            return EXIT if not self.text else None
        if value == "ctrl-l":
            return REDRAW
        if value == "ctrl-r":
            self._swap(self._redo, self._undo)
        elif value in _KEYS:
            self._command(_KEYS[value])
        return None

    def _clamp(self) -> None:
        """In normal mode the cursor is on a character, not after the last one."""
        start, end = self._line()
        self.cursor = max(min(self.cursor, end - 1), start)

    # -- undo --------------------------------------------------------------------------
    def _save(self) -> None:
        state = (self.text, self.cursor)
        if not self._undo or self._undo[-1][0] != self.text:
            self._undo.append(state)
        self._redo.clear()

    def _swap(self, source: List[Tuple[str, int]], target: List[Tuple[str, int]]) -> None:
        while source:
            text, cursor = source.pop()
            if text != self.text:
                target.append((self.text, self.cursor))
                self.text, self.cursor = text, cursor
                return

    # -- commands ----------------------------------------------------------------------
    def _command(self, keys: str):
        """Run ``keys`` if they are a whole command. True: it changed the text or
        began an insert; False: it did not; _MORE: more keys are needed; _BAD: none."""
        i, n = 0, len(keys)

        def count() -> Optional[int]:
            nonlocal i
            j = i
            while i < n and keys[i].isdigit() and (i > j or keys[i] != "0"):
                i += 1
            return int(keys[j:i]) if i > j else None

        c1 = count()
        if i == n:
            return _MORE
        key = keys[i]
        i += 1
        if key in "dcy":
            c2 = count()
            if i == n:
                return _MORE
            times = (c1 or 1) * (c2 or 1)
            if keys[i] == key:                  # dd cc yy: whole lines
                return self._operate(key, *self._lines(self.cursor, times - 1), linewise=True)
            if keys[i] in "ia":
                if i + 1 == n:
                    return _MORE
                span = self._object(keys[i], keys[i + 1], times)
                return _BAD if span is None else self._operate(key, *span)
            move = self._motion(keys[i:], times if c1 or c2 else None, operator=key)
            if move is _MORE or move is _BAD:
                return move
            target, inclusive, linewise = move
            if linewise:
                a, b = sorted((self.cursor, target))
                return self._operate(key, self._lines(a, 0)[0], self._lines(b, 0)[1], linewise=True)
            a, b = sorted((self.cursor, target))
            return self._operate(key, a, min(b + inclusive, len(self.text)))
        times = c1 or 1
        start, end = self._line()
        if key in "xXDCYsS":                    # short for an operator and a move
            if key in "xs":
                return self._operate("d" if key == "x" else "c", self.cursor, min(self.cursor + times, end))
            if key == "X":
                return self._operate("d", max(self.cursor - times, start), self.cursor)
            if key in "DC":
                return self._operate("d" if key == "D" else "c", self.cursor, self._lines(self.cursor, times - 1)[1])
            return self._operate("y" if key == "Y" else "c", *self._lines(self.cursor, times - 1), linewise=True)
        if key in "iaIAoO":
            self._save()
            if key == "a":
                self.cursor = min(self.cursor + 1, end)
            elif key == "I":
                self.cursor = start + len(self.text[start:end]) - len(self.text[start:end].lstrip())
            elif key == "A":
                self.cursor = end
            elif key in "oO":
                indent = " " * (len(self.text[start:end]) - len(self.text[start:end].lstrip(" "))) \
                    if self.python else ""
                if key == "o":
                    self.cursor = end
                    self.insert("\n" + indent)
                else:
                    self.cursor = start
                    self.insert(indent + "\n")
                    self.cursor = start + len(indent)
            self.normal = False
            return True
        if key == "r":
            if i == n:
                return _MORE
            if self.cursor + times > end:
                return _BAD
            self._save()
            at = self.cursor
            self.text = self.text[:at] + keys[i] * times + self.text[at + times:]
            self.cursor = at + times - 1
            return True
        if key == "~":
            if start == end:
                return _BAD
            self._save()
            at, to = self.cursor, min(self.cursor + times, end)
            self.text = self.text[:at] + self.text[at:to].swapcase() + self.text[to:]
            self.cursor = to
            return True
        if key == "J":                          # the next line joins this one, a space between
            changed = False
            for _ in range(max(times - 1, 1)):
                _, end = self._line()
                if end == len(self.text):
                    break
                if not changed:
                    self._save()
                head, rest = self.text[:end], self.text[end + 1:].lstrip(" ")
                gap = "" if rest[:1] in ("", "\n", ")") or head[-1:] in ("", " ", "\n") else " "
                self.text, self.cursor, changed = head + gap + rest, len(head), True
            return changed or _BAD
        if key in "pP":
            text = self.register.text * times
            if not text:
                return _BAD
            self._save()
            if self.register.linewise:
                if key == "p":
                    self.cursor = end
                    self.insert("\n" + text.rstrip("\n"))
                    self.cursor = end + 1
                else:
                    self.cursor = start
                    self.insert(text.rstrip("\n") + "\n")
                    self.cursor = start
            else:
                self.cursor = min(self.cursor + 1, end) if key == "p" else self.cursor
                self.insert(text)
                self.cursor -= 1
            return True
        if key == "u":
            for _ in range(times):
                self._swap(self._undo, self._redo)
            return False
        if key == ".":
            if not self._last or self._replaying:
                return _BAD
            last, self._replaying = self._last, True
            self._pending, self._events = "", []
            try:
                for event in last:
                    self.handle(event)
            finally:
                self._replaying = False
            return False
        if key in "jk" and not (key == "k" and start > 0 or key == "j" and end < len(self.text)):
            for _ in range(times):              # at the first or last line: the history
                self._recall(-1 if key == "k" else +1)
            self.cursor = 0 if "\n" not in self.text else self.cursor
            self._undo, self._redo = [], []
            return False
        move = self._motion(keys[i - 1:], c1, operator="")
        if move is _MORE or move is _BAD:
            return move
        self.cursor = move[0]
        return False

    def _operate(self, operator: str, a: int, b: int, linewise: bool = False):
        """Delete, change or yank ``text[a:b]``."""
        if a >= b and not linewise:
            if operator != "c":
                return _BAD
        taken = self.text[a:b]
        self.register.text = taken + ("\n" if linewise else "")
        self.register.linewise = linewise
        if operator == "y":
            self.cursor = self.cursor if linewise else a
            return False
        self._save()
        if linewise and operator == "d":        # the lines go, with one of their line breaks
            if b < len(self.text):
                b += 1
            elif a > 0:
                a -= 1
            self._delete(a, b)
            self.cursor = self._line()[0] if self.cursor < len(self.text) else self.text.rfind("\n") + 1
            return True
        self._delete(a, b)
        if operator == "c":
            self.normal = False
        return True

    # -- where things are --------------------------------------------------------------
    def _lines(self, at: int, more: int) -> Tuple[int, int]:
        """The start of the line ``at`` is on, and the end of the line ``more`` lines below."""
        start = self.text.rfind("\n", 0, at) + 1
        end = at
        for _ in range(more + 1):
            end = self.text.find("\n", end)
            if end < 0:
                return start, len(self.text)
            end += 1
        return start, end - 1

    def _motion(self, keys: str, count: Optional[int], operator: str):
        """Where the move ``keys`` goes from the cursor: (index, inclusive, linewise)."""
        text, at, times = self.text, self.cursor, count or 1
        start, end = self._line()
        key, arg = keys[0], keys[1:2]
        if key in "fFtT;,":
            if key in "fFtT":
                if not arg:
                    return _MORE
                self._find = (key, arg)
            elif not self._find:
                return _BAD
            else:
                key, arg = self._find
                if keys[0] == ",":
                    key = key.swapcase()
            forward, till = key in "ft", key in "tT"
            i = at
            for k in range(times):
                # A repeated t does not stop at the character it already stands before.
                skip = 1 if till and k == 0 and keys[0] in ";," else 0
                i = text.find(arg, i + 1 + skip, end) if forward else text.rfind(arg, start, max(i - skip, start))
                if i < 0:
                    return _BAD
            return (i - till if forward else i + till), forward, False
        if key == "g":
            if not arg:
                return _MORE
            if arg != "g":
                return _BAD
            return self._row(count or 1), False, True
        if key == "G":
            return self._row(count or text.count("\n") + 1), False, True
        if key in "jk":
            lines = text.split("\n")
            row = text.count("\n", 0, at) + (times if key == "j" else -times)
            row = min(max(row, 0), len(lines) - 1)
            offset = sum(len(line) + 1 for line in lines[:row])
            return offset + min(at - start, len(lines[row])), False, True
        if key == "h":
            return max(at - times, start), False, False
        if key in "l ":
            return min(at + times, end), False, False
        if key == "0":
            return start, False, False
        if key == "^":
            return start + len(text[start:end]) - len(text[start:end].lstrip()), False, False
        if key == "$":
            return self._lines(at, times - 1)[1], False, False
        if key in "wW":
            if operator == "c" and at < len(text) and not text[at].isspace():
                i, big = at, key == "W"                 # cw changes to the end of the word
                while i + 1 < len(text) and _kind(text[i + 1], big) == _kind(text[at], big):
                    i += 1
                if times > 1:
                    self.cursor = i
                    i = self._motion("E" if big else "e", times - 1, operator)[0]
                    self.cursor = at
                return i, True, False
            else:
                i = at
                for _ in range(times):
                    kind = _kind(text[i], key == "W") if i < len(text) else 0
                    while i < len(text) and kind and _kind(text[i], key == "W") == kind:
                        i += 1
                    while i < len(text) and text[i].isspace():
                        if operator and text[i] == "\n" and _ == times - 1:
                            break                       # dw does not take the line break
                        i += 1
                return i, False, False
        if key in "eE":
            i = at
            for _ in range(times):
                i += 1
                while i < len(text) and text[i].isspace():
                    i += 1
                if i >= len(text):
                    return (len(text) - 1 if text else 0), True, False
                kind = _kind(text[i], key == "E")
                while i + 1 < len(text) and _kind(text[i + 1], key == "E") == kind:
                    i += 1
            return i, True, False
        if key in "bB":
            i = at
            for _ in range(times):
                while i > 0 and text[i - 1].isspace():
                    i -= 1
                if i == 0:
                    break
                kind = _kind(text[i - 1], key == "B")
                while i > 0 and _kind(text[i - 1], key == "B") == kind:
                    i -= 1
            return i, False, False
        return _BAD

    def _row(self, number: int) -> int:
        """The first character that is not blank on line ``number`` (from 1)."""
        lines = self.text.split("\n")
        row = min(max(number, 1), len(lines)) - 1
        return sum(len(line) + 1 for line in lines[:row]) + len(lines[row]) - len(lines[row].lstrip())

    def _object(self, how: str, what: str, times: int) -> Optional[Tuple[int, int]]:
        """The text object ``i``/``a`` + ``what`` around the cursor, as a span."""
        text, at = self.text, self.cursor
        start, end = self._line()
        if what in "wW":
            if start == end:
                return None
            big = what == "W"
            a = b = at
            kind = _kind(text[at], big)
            while a > start and _kind(text[a - 1], big) == kind:
                a -= 1
            for k in range(times):
                if k:
                    if b >= end:
                        break
                    kind = _kind(text[b], big)
                while b < end and _kind(text[b], big) == kind:
                    b += 1
            if how == "a":                      # with the blanks after it, else those before
                if b < end and text[b] in " \t" and kind:
                    while b < end and text[b] in " \t":
                        b += 1
                elif kind:
                    while a > start and text[a - 1] in " \t":
                        a -= 1
                else:
                    kind = _kind(text[b], big) if b < end else 0
                    while b < end and kind and _kind(text[b], big) == kind:
                        b += 1
            return a, b
        if what in "\"'`":
            marks = [i for i in range(start, end) if text[i] == what
                     and (i == start or text[i - 1] != "\\")]
            for a, b in zip(marks[::2], marks[1::2]):
                if at <= b:                     # inside it, or it is the next one on the line
                    if how == "i":
                        return a + 1, b
                    while b + 1 < end and text[b + 1] in " \t":
                        b += 1
                    return a, b + 1
            return None
        if what in _PAIRS:
            left, right = _PAIRS[what]
            a, depth = at, 0
            while a >= 0:
                if text[a] == right and a != at:
                    depth += 1
                elif text[a] == left:
                    if depth == 0:
                        break
                    depth -= 1
                a -= 1
            if a < 0:
                return None
            b, depth = a + 1, 0
            while b < len(text):
                if text[b] == left:
                    depth += 1
                elif text[b] == right:
                    if depth == 0:
                        break
                    depth -= 1
                b += 1
            if b >= len(text):
                return None
            return (a + 1, b) if how == "i" else (a, b + 1)
        return None
