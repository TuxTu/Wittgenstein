"""
Everything the process prints becomes screen content.

Descriptors 1 and 2 are pointed at a pipe, so output reaches the screen
whoever writes it: ``print``, a warning, a logger that kept the old
``sys.stderr``, a C library, an engine's worker process. Nothing can write over
the frame behind the renderer's back. A thread reads the pipe and hands the
text to a sink.
"""
from __future__ import annotations

import codecs
import os
import sys
import threading
from typing import Callable

SYNC = "\x00\x1fwitt-sync\x1f\x00"   # written through the pipe: all earlier output has been read


class Capture:
    def __init__(self, sink: Callable[[str], None]):
        self.sink = sink
        self._seen = self._sent = 0
        self._cond = threading.Condition()
        self._saved = None
        self._closed = False

    def start(self) -> None:
        sys.stdout.flush(), sys.stderr.flush()
        self._saved = (os.dup(1), os.dup(2))
        self._read, write = os.pipe()
        os.dup2(write, 1), os.dup2(write, 2)
        os.close(write)
        self._streams = None
        if os.name == "nt":
            # Python's console streams write with the console API, which a pipe refuses.
            self._streams = (sys.stdout, sys.stderr)
            sys.stdout = open(1, "w", encoding="utf-8", errors="replace", closefd=False)
            sys.stderr = open(2, "w", encoding="utf-8", errors="replace", closefd=False)
        for stream in (sys.stdout, sys.stderr):     # a pipe would otherwise be block-buffered
            try:
                stream.reconfigure(line_buffering=True)
            except (AttributeError, ValueError):
                pass
        self._thread = threading.Thread(target=self._run, name="witt-output", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        decode = codecs.getincrementaldecoder("utf-8")("replace")
        held = ""
        while True:
            try:
                raw = os.read(self._read, 65536)
            except OSError:
                break
            if not raw:
                break
            text = held + decode.decode(raw)
            marks = text.count(SYNC)
            if marks:
                text = text.replace(SYNC, "")
            held = ""
            for n in range(len(SYNC) - 1, 0, -1):   # a mark the read cut in two waits for its rest
                if text.endswith(SYNC[:n]):
                    text, held = text[:-n], SYNC[:n]
                    break
            if text:
                try:
                    self.sink(text)
                except Exception:               # a sink that fails must not stop the reader
                    pass
            if marks:
                with self._cond:
                    self._seen += marks
                    self._cond.notify_all()
                if self._closed:
                    break

    def sync(self, timeout: float = 2.0) -> None:
        """Return once everything written so far has reached the sink."""
        if self._saved is None:
            return
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        with self._cond:
            self._sent += 1
            target = self._sent
            os.write(1, SYNC.encode())
            self._cond.wait_for(lambda: self._seen >= target, timeout)

    def stop(self) -> None:
        """Give descriptors 1 and 2 back to the terminal."""
        if self._saved is None:
            return
        self._closed = True
        self.sync()
        if self._streams:
            sys.stdout, sys.stderr = self._streams
        os.dup2(self._saved[0], 1), os.dup2(self._saved[1], 2)
        os.close(self._saved[0]), os.close(self._saved[1])
        self._saved = None
        self._thread.join(timeout=1.0)
        try:
            os.close(self._read)
        except OSError:
            pass


class Lines:
    """Text in, whole lines out: the sink that feeds a screen. A line that is
    not finished yet is shown as the screen's tail; a carriage return starts
    the line over, which is how progress bars redraw themselves."""

    def __init__(self, screen, on_change: Callable[[], None]):
        self.screen, self.on_change = screen, on_change
        self._part = ""

    @staticmethod
    def _visible(line: str) -> str:
        return line.rstrip("\r").rsplit("\r", 1)[-1]

    def __call__(self, text: str) -> None:
        with self.screen.lock:
            *whole, self._part = (self._part + text).split("\n")
            if whole:
                self.screen.add("\n".join(map(self._visible, whole)))
            keep = self._part.rfind("\r", 0, len(self._part.rstrip("\r"))) + 1
            self._part = self._part[keep:]          # only what is still visible is kept
            self.screen.set_tail(self._visible(self._part))
        self.on_change()

    def finish(self) -> None:
        """End the unfinished line, if any, so the next content starts on its own."""
        with self.screen.lock:
            if self._part:
                self("\n")
