"""
Keys: the characters a terminal sends, decoded into events.

    ("char", "a")          a character to insert
    ("key", "left")        a named key: enter, backspace, tab, esc, up, down, left,
                           right, home, end, delete, pageup, pagedown, word-left,
                           word-right, alt-enter, ctrl-a ... ctrl-z
    ("scroll", +1 | -1)    the mouse wheel: +1 is up (towards older content)
    ("paste", "text")      a bracketed paste, as it was copied
    ("eof", None)          the input is closed

A lone ESC is a key of its own (it switches modes), so an escape sequence is
told from it by time: what follows ESC within ``ESC_WAIT`` seconds belongs to it.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

Event = Tuple[str, object]
Read = Callable[[Optional[float]], Optional[str]]

ESC_WAIT = 0.1          # after ESC: is this a sequence?
SEQ_WAIT = 0.05         # inside a sequence: the next character

_CSI = {"A": "up", "B": "down", "C": "right", "D": "left", "H": "home", "F": "end",
        "1~": "home", "7~": "home", "4~": "end", "8~": "end", "3~": "delete",
        "5~": "pageup", "6~": "pagedown", "Z": "shift-tab",
        "1;5C": "word-right", "1;5D": "word-left", "1;3C": "word-right", "1;3D": "word-left",
        "1;2A": "pageup", "1;2B": "pagedown", "1;5A": "up", "1;5B": "down",
        "1;5H": "home", "1;5F": "end", "3;5~": "delete"}
_SS3 = {"A": "up", "B": "down", "C": "right", "D": "left", "H": "home", "F": "end"}
_CONTROL = {"\r": "enter", "\n": "enter", "\x7f": "backspace", "\x08": "backspace", "\t": "tab"}


def _plain(ch: str) -> Event:
    if ch in _CONTROL:
        return ("key", _CONTROL[ch])
    if ch < " ":
        return ("key", "ctrl-" + chr(ord(ch) + 96))
    return ("char", ch)


def read_event(read: Read, later: Optional[List[Event]] = None, alt: bool = True) -> Event:
    """Block until one whole event has arrived.

    ``later`` holds events that were read ahead; give the same list to every
    call. With it, ESC and a key typed right after it are the ESC key and then
    that key, where without it the pair is one unknown key. ``alt=False`` reads
    Alt+b, Alt+f and Alt+Backspace that way too (vim keys: ESC, then ``b``)."""
    if later:
        return later.pop(0)
    ch = read(None)
    if ch == "":
        return ("eof", None)
    if ch != "\x1b":
        return _plain(ch)

    def both(*chars: str) -> Event:
        """ESC, then the keys that came with it."""
        if later is None:
            return ("key", "unknown")
        later.extend(_plain(c) for c in chars if c)
        return ("key", "esc")

    nxt = read(ESC_WAIT)
    if nxt is None:
        return ("key", "esc")
    if nxt == "":
        return ("eof", None)
    if nxt in "\r\n":
        return ("key", "alt-enter")
    if nxt == "\x1b":                                 # Alt as Meta: ESC before the key's own sequence
        pending = ["\x1b"]
        read_event(lambda t: pending.pop() if pending else read(SEQ_WAIT if t is None else t) or "")
        return ("key", "unknown")
    if nxt == "O":                                    # application cursor keys
        third = read(SEQ_WAIT) or ""
        return ("key", _SS3[third]) if third in _SS3 else both("O", third)
    if nxt in ("b", "f") and alt:                     # Alt+Left / Alt+Right on a Mac
        return ("key", "word-left" if nxt == "b" else "word-right")
    if nxt in ("\x7f", "\x08") and alt:
        return ("key", "ctrl-w")                      # Alt+Backspace: delete a word
    if nxt != "[":
        return both(nxt)

    first = read(SEQ_WAIT)
    if not first:
        return both("[")
    if first == "M":                                  # legacy mouse: three more bytes
        button = read(SEQ_WAIT)
        read(SEQ_WAIT), read(SEQ_WAIT)
        return _wheel(ord(button) - 32 if button else -1)
    if first == "[":                                  # the Linux console's function keys
        read(SEQ_WAIT)
        return ("key", "unknown")
    body = first or ""
    while body and not ("@" <= body[-1] <= "~") and len(body) < 32:
        more = read(SEQ_WAIT)
        if not more:
            break
        body += more
    if body.startswith("<"):                          # SGR mouse: <button;x;y then M or m
        try:
            return _wheel(int(body[1:].split(";")[0]))
        except ValueError:
            return ("key", "unknown")
    if body == "200~":
        return ("paste", _paste(read))
    return ("key", _CSI.get(body, "unknown"))


def _wheel(button: int) -> Event:
    button &= ~(4 | 8 | 16)                           # shift, alt, ctrl held
    return ("scroll", 1) if button == 64 else ("scroll", -1) if button == 65 else ("key", "unknown")


def _paste(read: Read) -> str:
    """Everything up to the end-of-paste mark ``ESC [ 201 ~``."""
    end, text = "\x1b[201~", []
    while True:
        ch = read(2.0)                                # a terminal that never ends its paste
        if not ch:
            break
        text.append(ch)
        if ch == "~" and "".join(text[-len(end):]) == end:
            del text[-len(end):]
            break
    return "".join(text).replace("\r\n", "\n").replace("\r", "\n")
