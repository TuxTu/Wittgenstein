"""
The REPL: three modes over one session.

    >>>    COMMAND    Python, in a namespace with the model and the stored prompts
    >      INSTRUCT   a text, stored as a prompt and shown token by token
    chat>  CHAT       a message, answered by the model; the conversation is stored too

ESC goes from one to the next. There are three ways to show it:

``run_inline``   in the terminal as it is, like the Python prompt: output stays
                 in the terminal's own scrollback (the default)
``run_screen``   full screen: content scrolled by the wheel, redrawn on resize
``run_plain``    no terminal: lines in, results out (a line that starts with
                 ``> `` is an INSTRUCT prompt, one that starts with ``chat> `` a
                 message; with ``--instruct`` or ``--chat``, every line)
"""
from __future__ import annotations

import json
import os
import sys
from typing import Callable, Dict, List, Optional

from .capture import Capture, Lines
from .editor import EXIT, INTERRUPT, REDRAW, SWITCH, Editor, is_complete
from .keys import read_event
from .screen import DIM, PLAIN, Painter, Screen, hint_rows, layout_input
from .session import Quit, Session
from .terminal import ENTER, LEAVE, Terminal
from .tokens import TokenView
from .width import text_width

COMMAND, INSTRUCT, CHAT = "COMMAND", "INSTRUCT", "CHAT"
NEXT = {COMMAND: INSTRUCT, INSTRUCT: CHAT, CHAT: COMMAND}
LABEL = {COMMAND: (">>> ", "... "), INSTRUCT: ("> ", "  "), CHAT: ("chat> ", "      ")}
QUIT_WORDS = ("q", "quit", "exit", "quit()", "exit()")
PASTE_ON, PASTE_OFF = "\x1b[?2004h", "\x1b[?2004l"


# -- history that outlives the session -------------------------------------------------
def history_path() -> Optional[str]:
    """``$WITT_HISTORY`` (empty: keep none), else ``~/.witt_history``."""
    path = os.environ.get("WITT_HISTORY")
    if path is None:
        path = os.path.join(os.path.expanduser("~"), ".witt_history")
    return path or None


def load_history() -> Dict[str, List[str]]:
    history: Dict[str, List[str]] = {mode: [] for mode in NEXT}
    try:
        with open(history_path() or "", encoding="utf-8") as f:
            saved = json.load(f)
        for mode in history:
            history[mode] = [h for h in saved.get(mode, []) if isinstance(h, str)]
    except (OSError, ValueError, AttributeError):
        pass
    return history


def save_history(history: Dict[str, List[str]], keep: int = 1000) -> None:
    path = history_path()
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({mode: lines[-keep:] for mode, lines in history.items()}, f)
    except OSError:
        pass


def is_quit(text: str, session: Session) -> bool:
    """``q``, ``quit`` or ``exit`` alone on a line, unless ``q`` is a variable."""
    word = text.strip()
    return word.lower() in QUIT_WORDS and not (word in ("q", "Q") and word in session.namespace)


# -- the loop, the same for every view ---------------------------------------------------
class View:
    """What the loop needs from the thing that shows it."""
    _shape: Optional[str] = None            # the cursor shape last asked for (vim keys)
    vim = False                             # ESC is a key of the editor: never half of Alt+key

    def event(self):
        """The next key, paste or wheel step."""
        if not hasattr(self, "_later"):
            self._later: list = []
        return read_event(self.terminal.read, self._later, alt=not self.vim)

    def shape(self, editor: Editor) -> None:
        """A block cursor in vim's normal mode, a bar while inserting."""
        if editor.shape and editor.shape != self._shape:
            self.terminal.write(editor.shape)
            self._shape = editor.shape

    def unshape(self) -> None:
        if self._shape:
            from .vim import DEFAULT
            self.terminal.write(DEFAULT)
            self._shape = None

    def show(self, label: str, more: str, editor: Editor) -> None: ...
    def read(self): ...
    def scroll(self, lines: int) -> None: ...
    def page(self) -> int: return 0
    def redraw(self) -> None: ...
    def commit(self, label: str, more: str, text: str) -> None: ...
    def drop(self, label: str, more: str, text: str) -> None: ...
    def empty(self, label: str, more: str) -> None: ...
    def run(self, command: Callable[[], None]) -> None: ...


def loop(session: Session, view: View, mode: str, history: Dict[str, List[str]],
         vim: bool = False) -> None:
    if vim:
        from .vim import Register, VimEditor
        view.vim = True
        register = Register()               # what was yanked stays from one input to the next
    while True:
        label, more = LABEL[mode]
        if vim:
            editor: Editor = VimEditor(history[mode], mode == COMMAND, session.complete, register)
        else:
            editor = Editor(history[mode], python=mode == COMMAND, complete=session.complete)
        while True:
            view.show(label, more, editor)
            event = view.read()
            if event[0] == "scroll":
                view.scroll(event[1])
                continue
            if event in (("key", "pageup"), ("key", "pagedown")):
                view.scroll(view.page() if event[1] == "pageup" else -view.page())
                continue
            action = editor.handle(event)
            if action == REDRAW:
                view.redraw()
            elif action is not None:
                break
        text = editor.text
        if action == EXIT:
            view.drop(label, more, text)
            return
        if action == INTERRUPT:                 # Ctrl+C: the line is dropped, as in Python
            view.drop(label, more, text)
            print("KeyboardInterrupt")
            continue
        if action == SWITCH:
            view.drop(label, more, "")
            if mode == CHAT:
                session.end_chat()
            mode = NEXT[mode]
            continue
        if not text.strip():
            view.empty(label, more)
            continue
        view.commit(label, more, text)
        if mode == COMMAND and is_quit(text, session):
            return
        done: List[bool] = []

        def command() -> None:
            try:
                if mode == COMMAND:
                    session.execute(text)
                elif mode == INSTRUCT:
                    session.inspect(session.add_prompt(text))
                else:
                    session.reply(text)
            except Quit:
                done.append(True)
            except KeyboardInterrupt:
                print("KeyboardInterrupt", file=sys.stderr)
            except Exception as exc:
                print(f"[!] Error processing prompt: {exc}", file=sys.stderr)

        view.run(command)
        if done:
            return


# -- inline: like the Python prompt ------------------------------------------------------
class Inline(View):
    """Draws only the input being edited, where the cursor is; everything else
    is ordinary output that the terminal keeps and scrolls itself."""

    def __init__(self, terminal: Terminal, colour: bool):
        self.terminal, self.colour = terminal, colour
        self._above = 0                         # terminal rows between the input's top and the cursor
        self._rows: List[str] = []              # as last drawn, to find the top again after a resize
        self._width = 0

    def _draw(self, label, more, text, cursor, hint=(), final=False) -> None:
        width, height = self.terminal.size()
        rows, at = layout_input(label, more, text, cursor, width)
        room = max(height - 1, 1)
        if len(rows) > room and not final:      # taller than the screen: the part with the cursor
            top = min(max(0, at[0] - room + 1), len(rows) - room)
            rows, at = rows[top:top + room], (at[0] - top, at[1])
        hints = [] if final else hint_rows(list(hint), width, max(min(4, room - len(rows)), 0))
        if not self.colour:
            hints = [h.replace(DIM, "").replace(PLAIN, "") for h in hints]
        if self._width and width != self._width:
            # The terminal re-wrapped what was drawn: count the rows it takes now.
            self._above = sum(max(-(-text_width(r) // width), 1) for r in self._rows[:self._at[0]]) \
                + self._at[1] // width
        out = ["\x1b[?2026h", f"\x1b[{self._above}A" if self._above else "", "\r\x1b[J",
               "\r\n".join(rows + hints)]
        if final:
            out.append("\r\n")
            self._above, self._rows, self._width = 0, [], 0
        else:
            up = len(rows) + len(hints) - 1 - at[0]
            out.append((f"\x1b[{up}A" if up else "") + "\r" + (f"\x1b[{at[1]}C" if at[1] else ""))
            self._above, self._rows, self._at, self._width = at[0], rows, at, width
        out.append("\x1b[?2026l")
        self.terminal.write("".join(out))

    def show(self, label, more, editor):
        self.terminal.editing()
        self._draw(label, more, editor.text, editor.cursor, editor.hint)
        self.shape(editor)

    def read(self):
        return self.event()

    def redraw(self):
        self.terminal.write("\x1b[2J\x1b[H")
        self._above, self._rows, self._width = 0, [], 0

    def commit(self, label, more, text):
        self._draw(label, more, text, len(text), final=True)

    def drop(self, label, more, text):
        if text:
            self._draw(label, more, text, len(text), final=True)
        else:                                   # nothing typed: the prompt's row is reused
            self.terminal.write((f"\x1b[{self._above}A" if self._above else "") + "\r\x1b[J")
            self._above, self._rows, self._width = 0, [], 0
        self.terminal.cooked()

    def empty(self, label, more):               # Enter on nothing: a new prompt, as in Python
        self._draw(label, more, "", 0, final=True)

    def run(self, command):
        # The command owns the terminal as any program does: its output scrolls,
        # Ctrl+C interrupts it, and it may read the keyboard (input(), a debugger).
        self.terminal.write(PASTE_OFF)
        self.terminal.cooked()
        try:
            command()
        except KeyboardInterrupt:
            print("KeyboardInterrupt", file=sys.stderr)
        finally:
            sys.stdout.flush(), sys.stderr.flush()
            self.terminal.write(PASTE_ON)

    def tokens(self, view: TokenView) -> None:
        rows = view.rows(self.terminal.size()[0])
        if self.colour:                         # the marker rows, dimmed
            rows = [f"{DIM}{r}{PLAIN}" if i % 2 and r else r for i, r in enumerate(rows)]
        print("\n".join(rows))


def banner(model) -> str:
    return (f"witt: {model!r}\n"
            f'Type "help" for more. ESC: the next mode, COMMAND >>>, INSTRUCT >, CHAT chat>.')


def run_inline(model, terminal: Terminal, mode: str = COMMAND, vim: bool = False) -> None:
    colour = "NO_COLOR" not in os.environ
    view = Inline(terminal, colour)
    session = Session(model, view.tokens)
    history = load_history()
    print(banner(model), flush=True)
    terminal.write(PASTE_ON)
    try:
        loop(session, view, mode, history, vim)
    finally:
        view.unshape()
        terminal.write(PASTE_OFF)
        terminal.restore()
        save_history(history)


# -- full screen -----------------------------------------------------------------------
def welcome(mode: str) -> str:
    return (f"Starting in {mode} mode. Press ESC to switch modes.\n"
            f"Type 'help' in COMMAND mode for available commands.\n")


class FullScreen(View):
    def __init__(self, terminal: Terminal, capture: Capture):
        self.terminal, self.capture = terminal, capture
        self.screen = Screen(terminal)
        self.painter = Painter(self.screen)
        self.lines = Lines(self.screen, self.painter.request)

    def settle(self) -> None:
        """Everything printed so far is on the screen, as whole lines."""
        self.capture.sync()
        self.lines.finish()

    def tokens(self, view: TokenView) -> None:
        self.settle()
        self.screen.add_tokens(view)

    def show(self, label, more, editor):
        self.settle()
        self.screen.set_input(label, more, editor.text, editor.cursor, editor.hint)
        self.screen.draw()
        self.shape(editor)

    def read(self):
        return self.event()

    def scroll(self, lines):
        self.screen.scroll(lines)

    def page(self):
        return max(self.terminal.size()[1] - 2, 1)

    def redraw(self):
        self.screen.draw(force=True)

    def commit(self, label, more, text):
        self.screen.clear_input()
        first, *rest = text.split("\n")
        self.screen.add("\n".join([label + first] + [more + line for line in rest]))
        self.screen.draw()

    def drop(self, label, more, text):
        if text:
            self.commit(label, more, text)

    def run(self, command):
        self.terminal.running()                 # Ctrl+C now interrupts the command
        try:
            command()
        except KeyboardInterrupt:
            print("KeyboardInterrupt", file=sys.stderr)
        finally:
            try:
                self.settle()
            except KeyboardInterrupt:
                pass
            self.terminal.editing()


def run_screen(model, terminal: Terminal, capture: Capture, mode: str = COMMAND,
               vim: bool = False) -> None:
    """The full-screen REPL. ``capture`` already routes the process's output;
    for as long as this runs, it goes to the screen."""
    view = FullScreen(terminal, capture)
    session = Session(model, view.tokens)
    history = load_history()
    passthrough = capture.sink
    terminal.write(ENTER)
    terminal.editing()
    capture.sync()
    capture.sink = view.lines
    view.painter.start()
    try:
        view.screen.add(welcome(mode))
        loop(session, view, mode, history, vim)
    finally:
        view.painter.stop()
        view.unshape()
        capture.sync()
        capture.sink = passthrough
        terminal.write(LEAVE)
        terminal.restore()
        save_history(history)


# -- no terminal -----------------------------------------------------------------------
def run_plain(model, mode: str = COMMAND, stdin=None, width: int = 0) -> None:
    """The REPL without a terminal: a line in, its output out."""
    import shutil
    stdin = stdin or sys.stdin
    session = Session(model, lambda view: print(
        view.render(width or shutil.get_terminal_size().columns)))
    echo = not stdin.isatty()
    try:                                        # results before the errors they precede
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    pending: List[str] = []
    while True:
        if not echo:
            sys.stdout.write(LABEL[COMMAND][1] if pending else LABEL[mode][0])
            sys.stdout.flush()
        line = stdin.readline()
        if not line:
            break
        line = line.rstrip("\r\n")
        marked = None if pending else next(
            (m for m in (INSTRUCT, CHAT) if line.startswith(LABEL[m][0])), None)
        said = None if pending else marked or mode
        if echo:                                # as it would look typed
            print("" if marked else LABEL[COMMAND][1] if pending else LABEL[said][0], line, sep="")
        if said != CHAT and not pending:        # any other line leaves CHAT mode
            session.end_chat()
        if said in (INSTRUCT, CHAT):
            text = line[len(LABEL[said][0]):] if marked else line
            try:
                if text.strip():
                    session.reply(text) if said == CHAT else session.inspect(session.add_prompt(text))
            except Exception as exc:
                print(f"[!] Error processing prompt: {exc}", file=sys.stderr)
            continue
        pending.append(line)
        source = "\n".join(pending)
        if not is_complete(source):
            continue
        pending = []
        if is_quit(source, session):
            break
        if source.strip():
            try:
                session.execute(source.rstrip())
            except Quit:
                break
    if pending:
        try:
            session.execute("\n".join(pending).rstrip())
        except Quit:
            pass

