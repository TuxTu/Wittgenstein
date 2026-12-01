"""
The terminal, on any platform, with the standard library only.

One class per platform gives the same four things: characters from the keyboard
one at a time (with a timeout), writes that reach the screen at once, the size,
and the two input modes the REPL needs (``editing``: every key comes to us;
``running``: Ctrl+C interrupts the command that runs, and nothing is echoed;
``cooked``: as the terminal was found).

Unix uses ``termios``; Windows uses the console API through ``ctypes`` with
virtual-terminal sequences on, so everything above this file writes and reads
the same escape sequences on both.
"""
from __future__ import annotations

import codecs
import os
import shutil
import sys
from typing import Optional, Tuple

ENTER = ("\x1b[?1049h"      # the alternate screen (as vim and less use)
         "\x1b[2J\x1b[H"
         "\x1b[?1000h"      # mouse buttons, which is where the wheel is reported
         "\x1b[?1006h"      # ... in the SGR encoding
         "\x1b[?2004h")     # pastes arrive bracketed, not as typing
LEAVE = "\x1b[?2004l\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[?1049l"


class Terminal:
    """Base: output and size. ``fd`` is a descriptor of the real terminal that
    stays valid when descriptors 1 and 2 are redirected (``capture.py``)."""

    def __init__(self):
        self.fd = os.dup(sys.__stdout__.fileno())
        self._decode = codecs.getincrementaldecoder("utf-8")("replace")

    def write(self, data: str) -> None:
        raw = data.encode("utf-8", "replace")
        while raw:
            raw = raw[os.write(self.fd, raw):]

    def size(self) -> Tuple[int, int]:
        """(columns, rows), never smaller than 2 x 2."""
        try:
            cols, rows = os.get_terminal_size(self.fd)
        except (OSError, ValueError):
            cols, rows = shutil.get_terminal_size()
        return max(cols, 2), max(rows, 2)

    # -- overridden per platform -------------------------------------------------
    def read(self, timeout: Optional[float] = None) -> Optional[str]:
        """One character, or None if none comes within ``timeout`` seconds
        (None: wait). ``""`` means the input is closed."""
        raise NotImplementedError

    def editing(self) -> None: ...
    def running(self) -> None: ...
    def cooked(self) -> None: ...
    def restore(self) -> None: ...

    def close(self) -> None:
        self.restore()
        os.close(self.fd)


class PosixTerminal(Terminal):
    def __init__(self):
        import termios
        super().__init__()
        self._in = sys.__stdin__.fileno()
        self._saved = termios.tcgetattr(self._in)

    def read(self, timeout=None):
        import select
        while True:
            if timeout is not None and not select.select([self._in], [], [], timeout)[0]:
                return None
            try:
                raw = os.read(self._in, 1)
            except InterruptedError:
                continue
            if not raw:
                return ""
            ch = self._decode.decode(raw)         # "" until a multi-byte character is whole
            if ch:
                return ch
            timeout = None if timeout is None else 0.05

    def _mode(self, signals: bool) -> None:
        import termios
        import tty
        tty.setraw(self._in, termios.TCSADRAIN)
        attrs = termios.tcgetattr(self._in)
        if signals:
            # Ctrl+C is SIGINT again and Enter ends a line, so input() works (unechoed).
            # Ctrl+\ and Ctrl+Z stay keys: quitting or stopping here would leave the
            # terminal on the alternate screen.
            attrs[0] |= termios.ICRNL
            attrs[3] |= termios.ISIG | termios.ICANON
            attrs[6][termios.VQUIT] = attrs[6][termios.VSUSP] = b"\0"
        termios.tcsetattr(self._in, termios.TCSADRAIN, attrs)

    def editing(self):
        self._mode(signals=False)

    def running(self):
        self._mode(signals=True)

    def cooked(self):
        """The mode the terminal was found in: lines, echo, Ctrl+C as a signal.
        What a command runs in when it owns the terminal (the inline REPL)."""
        import termios
        try:
            termios.tcsetattr(self._in, termios.TCSADRAIN, self._saved)
        except termios.error:
            pass

    def restore(self):
        import termios
        try:
            termios.tcflush(self._in, termios.TCIFLUSH)   # unread mouse reports are not shell input
            termios.tcsetattr(self._in, termios.TCSADRAIN, self._saved)
        except termios.error:
            pass


class WindowsTerminal(Terminal):
    _ECHO, _LINE, _PROCESSED, _MOUSE, _QUICK_EDIT, _EXTENDED, _VT_INPUT = \
        0x4, 0x2, 0x1, 0x10, 0x40, 0x80, 0x200
    _VT_OUTPUT = 0x4
    # Keys the console reports by code when it does not translate them itself.
    _VK = {0x26: "\x1b[A", 0x28: "\x1b[B", 0x27: "\x1b[C", 0x25: "\x1b[D", 0x24: "\x1b[H",
           0x23: "\x1b[F", 0x2E: "\x1b[3~", 0x21: "\x1b[5~", 0x22: "\x1b[6~"}

    def __init__(self):
        import ctypes
        import msvcrt
        from ctypes import wintypes
        super().__init__()
        k32 = self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)   # our own prototypes
        k32.GetStdHandle.restype = wintypes.HANDLE
        k32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]

        class Key(ctypes.Structure):
            _fields_ = [("down", wintypes.BOOL), ("repeat", wintypes.WORD),
                        ("vk", wintypes.WORD), ("scan", wintypes.WORD),
                        ("char", wintypes.WCHAR), ("state", wintypes.DWORD)]

        class Mouse(ctypes.Structure):
            _fields_ = [("x", wintypes.SHORT), ("y", wintypes.SHORT),
                        ("buttons", wintypes.DWORD), ("state", wintypes.DWORD),
                        ("flags", wintypes.DWORD)]

        class Event(ctypes.Union):
            _fields_ = [("key", Key), ("mouse", Mouse), ("raw", ctypes.c_byte * 16)]

        class Record(ctypes.Structure):
            _fields_ = [("type", wintypes.WORD), ("event", Event)]

        class Info(ctypes.Structure):
            _fields_ = [("size", wintypes.SHORT * 2), ("cursor", wintypes.SHORT * 2),
                        ("attributes", wintypes.WORD), ("window", wintypes.SHORT * 4),
                        ("largest", wintypes.SHORT * 2)]

        self._Record, self._Info, self._ctypes = Record, Info, ctypes
        k32.ReadConsoleInputW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Record), wintypes.DWORD,
                                          ctypes.POINTER(wintypes.DWORD)]
        k32.GetConsoleScreenBufferInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Info)]
        self._hin = k32.GetStdHandle(-10)
        self._hout = msvcrt.get_osfhandle(self.fd)
        self._saved_in, self._saved_out = self._get(self._hin), self._get(self._hout)
        self._saved_cp = k32.GetConsoleOutputCP()
        # Escape sequences are obeyed on output ...
        if not k32.SetConsoleMode(self._hout, self._saved_out | self._VT_OUTPUT | 0x1):
            raise OSError("this console does not understand escape sequences")
        k32.SetConsoleOutputCP(65001)             # what we write is UTF-8
        self._queue: list = []                    # characters read and not yet handed out
        self._high = ""                           # the first half of a character outside the BMP

    def _get(self, handle) -> int:
        mode = self._ctypes.c_uint32()
        if not self._k32.GetConsoleMode(handle, self._ctypes.byref(mode)):
            raise OSError("not a console")
        return mode.value

    def size(self):
        info = self._Info()
        if self._k32.GetConsoleScreenBufferInfo(self._hout, self._ctypes.byref(info)):
            left, top, right, bottom = info.window
            return max(right - left + 1, 2), max(bottom - top + 1, 2)
        return super().size()

    def _fill(self) -> None:
        """Read one console event into the queue of characters (it may add none)."""
        record, count = self._Record(), self._ctypes.c_uint32()
        if not self._k32.ReadConsoleInputW(self._hin, self._ctypes.byref(record), 1,
                                           self._ctypes.byref(count)) or not count.value:
            self._queue.append("")                # the input is closed
            return
        if record.type == 1:                      # a key
            key = record.event.key
            ch = key.char
            if ch != "\0" and (key.down or key.vk == 0x12):    # Alt+digits arrive on release
                if "\ud800" <= ch <= "\udbff":
                    self._high = ch
                    return
                if self._high:
                    ch = (self._high + ch).encode("utf-16", "surrogatepass").decode("utf-16", "replace")
                    self._high = ""
                self._queue.extend([ch] * max(key.repeat, 1))
            elif key.down and key.vk in self._VK:
                self._queue.extend(self._VK[key.vk] * max(key.repeat, 1))
        elif record.type == 2 and record.event.mouse.flags == 0x4:   # the wheel, untranslated
            up = self._ctypes.c_int32(record.event.mouse.buttons).value > 0
            self._queue.extend(f"\x1b[<{64 if up else 65};1;1M")

    def read(self, timeout=None):
        import time
        end = None if timeout is None else time.monotonic() + timeout
        while not self._queue:
            if end is not None:
                left = end - time.monotonic()
                if left <= 0 or self._k32.WaitForSingleObject(self._hin, int(left * 1000) + 1) != 0:
                    return None
            self._fill()
        return self._queue.pop(0)

    def _mode(self, signals: bool, mouse: bool = True) -> None:
        # ... and arrow keys, the mouse wheel and pastes arrive as escape sequences.
        mode = (self._saved_in | self._VT_INPUT | self._EXTENDED | self._MOUSE) \
            & ~(self._ECHO | self._LINE | self._QUICK_EDIT | self._PROCESSED)
        self._k32.SetConsoleMode(self._hin, mode | (self._PROCESSED if signals else 0))

    def editing(self):
        self._mode(signals=False)

    def running(self):
        self._mode(signals=True)

    def cooked(self):
        self._k32.SetConsoleMode(self._hin, self._saved_in)

    def restore(self):
        self._k32.SetConsoleMode(self._hin, self._saved_in)
        self._k32.SetConsoleMode(self._hout, self._saved_out)
        self._k32.SetConsoleOutputCP(self._saved_cp)


def is_interactive() -> bool:
    """True when both ends are a terminal that can be driven with escape sequences."""
    try:
        if not (sys.__stdin__.isatty() and sys.__stdout__.isatty()):
            return False
    except (AttributeError, ValueError):
        return False
    return os.name == "nt" or os.environ.get("TERM", "dumb") != "dumb"


def open_terminal() -> Terminal:
    """Raises OSError where the terminal cannot be driven (the caller falls
    back to the plain REPL)."""
    return WindowsTerminal() if os.name == "nt" else PosixTerminal()
