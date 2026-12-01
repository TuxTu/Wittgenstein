"""
The screen: everything shown, redrawn from one description.

The content is a list of items (lines of text, token views) that only grows.
A frame is computed from it for the terminal's current size: the content,
wrapped; the window the scroll offset selects (0 = the newest lines); a line
that says how far the view is scrolled; and the input line being edited. Only
the rows that differ from the frame on the screen are rewritten, so typing
costs one row and a resize costs one frame.

Every method may be called from any thread: output arrives from a reader
thread while the main thread edits the input line.
"""
from __future__ import annotations

import threading
from typing import List, Optional, Tuple, Union

from .terminal import Terminal
from .tokens import TokenView
from .width import cell_width, clean, text_width, wrap

Item = Union[str, TokenView]


DIM, PLAIN = "\x1b[2m", "\x1b[0m"


def hint_rows(names: List[str], width: int, most: int = 4) -> List[str]:
    """The candidates of a completion, in at most ``most`` dimmed rows."""
    if not names or most <= 0:
        return []
    rows = wrap("  ".join(names), width)
    if len(rows) > most:
        rows = rows[:most]
        rows[-1] = rows[-1][:max(width - 2, 0)].rstrip() + " …"
    return [f"{DIM}{row}{PLAIN}" for row in rows]


def layout_input(label: str, more: str, text: str, cursor: int,
                 width: int) -> Tuple[List[str], Tuple[int, int]]:
    """The rows of an input (``label`` before its first line, ``more`` before
    the others) and the (row, column) of the cursor, which is an index in ``text``."""
    rows: List[str] = []
    at = (0, 0)
    index = 0
    for n, line in enumerate(text.split("\n")):
        row = label if n == 0 else more
        used = text_width(row)
        for ch in line:
            shown = ch if cell_width(ch) or ch > "\x9f" else clean(ch)
            w = text_width(shown)
            if used + w > width:
                rows.append(row)
                row, used = "", 0
            if index == cursor:
                at = (len(rows), used)
            row += shown
            used += w
            index += 1
        if index == cursor:
            if used >= width:                   # the cursor is past the last column
                rows.append(row)
                row, used = "", 0
            at = (len(rows), used)
        rows.append(row)
        index += 1                              # the line break
    return rows, at


class Screen:
    def __init__(self, terminal: Terminal):
        self.terminal = terminal
        self.lock = threading.RLock()
        self._items: List[Item] = []
        self._tail = ""                         # output whose line is not finished yet
        self._scroll = 0
        self._input: Optional[Tuple[str, str, str, int]] = None
        self._hint: List[str] = []
        # The content wrapped at one width: rows of the first ``_done`` items.
        self._width = 0
        self._rows: List[str] = []
        self._done = 0
        # What is on the terminal now.
        self._shown: List[str] = []
        self._shown_size = (0, 0)
        self._shown_cursor: Optional[Tuple[int, int]] = None
        self._dirty = True

    # -- content ---------------------------------------------------------------
    def add(self, text: str) -> None:
        """Append lines of text. New content brings the view back to the newest lines."""
        with self.lock:
            self._items.extend(clean(line.replace("\r", "")) for line in text.split("\n"))
            self._scroll, self._dirty = 0, True

    def add_tokens(self, view: TokenView) -> None:
        with self.lock:
            self._items.append(view)
            self._scroll, self._dirty = 0, True

    def set_tail(self, text: str) -> None:
        with self.lock:
            if text != self._tail:
                self._tail, self._dirty = text, True

    def clear(self) -> None:
        with self.lock:
            self._items, self._tail, self._scroll = [], "", 0
            self._rows, self._done, self._dirty = [], 0, True

    @property
    def scroll_offset(self) -> int:
        return self._scroll

    def scroll(self, lines: int) -> None:
        """Move the view ``lines`` towards older content (negative: newer). The
        offset is kept within the content when the frame is computed."""
        with self.lock:
            self._scroll = max(0, self._scroll + lines)
            self._dirty = True

    def set_input(self, label: str, more: str, text: str, cursor: int,
                  hint: List[str] = ()) -> None:
        with self.lock:
            self._input, self._hint, self._dirty = (label, more, text, cursor), list(hint), True

    def clear_input(self) -> None:
        with self.lock:
            self._input, self._hint, self._dirty = None, [], True

    # -- the frame -------------------------------------------------------------
    def _content(self, width: int) -> List[str]:
        if width != self._width:
            self._width, self._rows, self._done = width, [], 0
        for item in self._items[self._done:]:
            self._rows.extend(wrap(item, width) if isinstance(item, str) else item.rows(width))
        self._done = len(self._items)
        return self._rows

    def frame(self, width: int, height: int) -> Tuple[List[str], Optional[Tuple[int, int]]]:
        """The rows to show, top first, and where the cursor is (None: hidden)."""
        with self.lock:
            content = self._content(width)
            tail = wrap(clean(self._tail), width) if self._tail else []
            total = len(content) + len(tail)

            entry: List[str] = []
            at = None
            if self._input is not None:
                entry, at = layout_input(*self._input, width)
                room = max(height - 1, 1)       # a long input never takes the whole screen
                if len(entry) > room:
                    top = min(max(0, at[0] - room + 1), len(entry) - room)
                    entry, at = entry[top:top + room], (at[0] - top, at[1])
                entry = entry + hint_rows(self._hint, width, max(min(4, room - len(entry)), 0))

            for _ in range(2):                  # the indicator's row changes how much fits
                space = max(height - len(entry) - (1 if self._scroll else 0), 0)
                self._scroll = max(0, min(self._scroll, total - space))
            end = total - self._scroll
            start = max(0, end - space)
            rows = content[start:min(end, len(content))]
            rows += tail[max(0, start - len(content)):max(0, end - len(content))]
            if self._scroll:
                note = f"── {self._scroll} more lines below ──"[:width]
                rows.append(f"{DIM}{note}{PLAIN}")
            if at is not None:
                at = (len(rows) + at[0], at[1])
            return rows + entry, at

    def draw(self, force: bool = False) -> None:
        """Bring the terminal to the current frame, writing only what changed."""
        with self.lock:
            size = self.terminal.size()
            if not (force or self._dirty or size != self._shown_size):
                return
            rows, at = self.frame(*size)
            out = ["\x1b[?2026h\x1b[?25l"]      # one atomic update, where the terminal can
            if force or size != self._shown_size:
                out.append("\x1b[2J")
                self._shown = []
            shift = self._shift(rows, size[1])
            if shift > 0:                       # the terminal moves the rows that only moved:
                out.append(f"\x1b[{size[1]};1H" + "\n" * shift)       # a line feed at the bottom
            elif shift < 0:
                out.append("\x1b[1;1H" + "\x1bM" * -shift)             # a reverse index at the top
            for i, row in enumerate(rows):
                if i >= len(self._shown) or self._shown[i] != row:
                    # Erase first: erasing after a full row would take its last cell.
                    out.append(f"\x1b[{i + 1};1H\x1b[2K{row}")
            if len(rows) < len(self._shown):
                out.append(f"\x1b[{len(rows) + 1};1H\x1b[J")
            if at is not None:
                out.append(f"\x1b[{min(at[0], size[1] - 1) + 1};{min(at[1], size[0] - 1) + 1}H\x1b[?25h")
            out.append("\x1b[?2026l")
            if len(out) > 2 or at != self._shown_cursor or at is None:
                self.terminal.write("".join(out))
            self._shown, self._shown_size, self._shown_cursor = rows, size, at
            self._dirty = False


    def _shift(self, rows: List[str], height: int) -> int:
        """How many rows the terminal should scroll before the frame is drawn
        (positive: up), so that output that pushes the content up, or one step
        of the wheel, rewrites the rows that are new and not the whole screen.
        Updates ``_shown`` to what the terminal holds after that scroll."""
        old = self._shown + [""] * (height - len(self._shown))
        new = rows + [""] * (height - len(rows))
        if len(old) != height or len(new) != height or height < 4:
            return 0

        def same(k: int) -> int:                # rows already right after scrolling up by k
            return sum(1 for i in range(max(0, -k), min(height, height - k))
                       if new[i] and new[i] == old[i + k])

        best = max((k for k in (1, 2, 3, -1, -2, -3) if abs(k) < height), key=same, default=0)
        if best == 0 or same(best) < same(0) + 3:
            return 0
        blank = [""] * abs(best)
        self._shown = old[best:] + blank if best > 0 else blank + old[:best]
        return best


class Painter:
    """Redraws the screen when output arrives or the terminal is resized, at
    most ``fps`` times a second, from its own thread: the main thread may be
    busy running a command."""

    def __init__(self, screen: Screen, fps: float = 30.0):
        self.screen, self._pause = screen, 1.0 / fps
        self._wake, self._stop = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._run, name="witt-painter", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def request(self) -> None:
        self._wake.set()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.1)                # also the interval a resize is noticed in
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self.screen.draw()
            except (OSError, ValueError):
                break
            self._stop.wait(self._pause)
