"""A terminal small enough to read: it obeys the escape sequences the REPL's
renderer writes and keeps the screen as rows of text, so a test can look at
what a person would see. ``Session`` runs a program in a pseudo-terminal with
this as its screen."""
import os
import re
import select
import time

_SEQ = re.compile(r"\x1b\[([0-9;?<]*) ?([A-Za-z~])")


class Screen:
    def __init__(self, cols=80, rows=24):
        self.resize(cols, rows)
        self.alternate = self.sync = False
        self.cursor_visible = True
        self.cursor_shape = 0                   # DECSCUSR: 0 default, 2 block, 6 bar
        self._pending = ""

    def resize(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.cells = [[" "] * cols for _ in range(rows)]
        self.r = self.c = 0

    def feed(self, data: str):
        data = self._pending + data
        self._pending = ""
        i = 0
        while i < len(data):
            ch = data[i]
            if ch == "\x1b" and data[i + 1:i + 2] == "M":      # reverse index
                if self.r == 0:
                    self.cells = [[" "] * self.cols] + self.cells[:-1]
                else:
                    self.r -= 1
                i += 2
                continue
            if ch == "\x1b":
                m = _SEQ.match(data, i)
                if not m:
                    if len(data) - i < 24:              # a sequence cut by the read
                        self._pending = data[i:]
                        return
                    i += 1
                    continue
                self._csi(m.group(1), m.group(2))
                i = m.end()
                continue
            if ch == "\r":
                self.c = 0
            elif ch == "\n":
                if self.r == self.rows - 1:                     # a line feed at the bottom scrolls
                    self.cells = self.cells[1:] + [[" "] * self.cols]
                else:
                    self.r += 1
            elif ch >= " ":
                if self.c >= self.cols:                 # wrote past the last column
                    self.c, self.r = 0, min(self.r + 1, self.rows - 1)
                self.cells[self.r][self.c] = ch
                self.c += 1
                import unicodedata
                if unicodedata.east_asian_width(ch) in ("W", "F"):
                    if self.c < self.cols:
                        self.cells[self.r][self.c] = ""
                    self.c += 1
            i += 1

    def _csi(self, args: str, final: str):
        if args.startswith("?"):
            on = final == "h"
            for mode in args[1:].split(";"):
                if mode == "1049":
                    self.alternate = on
                    self.cells = [[" "] * self.cols for _ in range(self.rows)]
                elif mode == "25":
                    self.cursor_visible = on
                elif mode == "2026":
                    self.sync = on
            return
        n = [int(a) if a else 0 for a in args.split(";")] if args else [0]
        if final == "H":
            self.r = min(max(n[0], 1), self.rows) - 1
            self.c = min(max(n[1] if len(n) > 1 else 1, 1), self.cols) - 1
        elif final == "J":
            if n[0] == 2:
                self.cells = [[" "] * self.cols for _ in range(self.rows)]
            else:
                self.cells[self.r][self.c:] = [" "] * (self.cols - self.c)
                for r in range(self.r + 1, self.rows):
                    self.cells[r] = [" "] * self.cols
        elif final == "K":
            if n[0] == 2:
                self.cells[self.r] = [" "] * self.cols
            else:
                self.cells[self.r][self.c:] = [" "] * (self.cols - self.c)
        elif final in "ABCD":
            k = max(n[0], 1)
            if final == "A":
                self.r = max(self.r - k, 0)
            elif final == "B":
                self.r = min(self.r + k, self.rows - 1)
            elif final == "C":
                self.c = min(self.c + k, self.cols - 1)
            else:
                self.c = max(self.c - k, 0)
        elif final == "m":
            pass
        elif final == "q":                      # the cursor's shape
            self.cursor_shape = n[0]
        else:
            raise AssertionError(f"the renderer wrote an escape sequence this "
                                 f"terminal does not know: CSI {args}{final}")

    @property
    def lines(self):
        return ["".join(row).rstrip() for row in self.cells]

    @property
    def text(self):
        lines = self.lines
        while lines and not lines[-1]:
            lines.pop()
        return "\n".join(lines)


class Session:
    """A program running in a pseudo-terminal."""

    def __init__(self, argv, cols=80, rows=24, env=None):
        import fcntl
        import pty
        import struct
        import termios
        self.screen = Screen(cols, rows)
        self.raw = ""
        import warnings
        with warnings.catch_warnings():                 # the child execs at once
            warnings.simplefilter("ignore", DeprecationWarning)
            self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.execvpe(argv[0], argv, {**os.environ, "TERM": "xterm-256color", **(env or {})})
        self._ioctl = lambda c, r: fcntl.ioctl(self.fd, termios.TIOCSWINSZ,
                                               struct.pack("HHHH", r, c, 0, 0))
        self._ioctl(cols, rows)

    def resize(self, cols, rows):
        import signal
        self.pump(0.05)
        self.screen.resize(cols, rows)
        self._ioctl(cols, rows)
        os.kill(self.pid, signal.SIGWINCH)

    def send(self, data: str):
        os.write(self.fd, data.encode())

    def pump(self, seconds=0.2):
        """Read what the program writes for ``seconds``."""
        end = time.monotonic() + seconds
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return
            if select.select([self.fd], [], [], left)[0]:
                try:
                    data = os.read(self.fd, 65536)
                except OSError:
                    return
                if not data:
                    return
                text = data.decode("utf-8", "replace")
                self.raw += text
                self.screen.feed(text)

    def wait_for(self, predicate, timeout=60.0, what=""):
        """Read until ``predicate(screen)`` holds (a str: until it is on the screen)."""
        test = (lambda s: predicate in s.text) if isinstance(predicate, str) else predicate
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pump(0.05)
            if not self.screen.sync and test(self.screen):
                return
        raise AssertionError(f"timed out waiting for {what or predicate!r}; the screen:\n"
                             f"{self.screen.text}")

    def close(self):
        """Wait for the program to end and return its exit status."""
        end = time.monotonic() + 30
        while time.monotonic() < end:
            self.pump(0.05)
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                os.close(self.fd)
                return os.waitstatus_to_exitcode(status)
        os.kill(self.pid, 9)
        os.waitpid(self.pid, 0)
        raise AssertionError("the program did not exit")
