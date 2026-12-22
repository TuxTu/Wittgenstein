"""
The session behind a front end in another process (``witt --tui``, the Node.js
interface in ``witt/cli/tui``): requests in on stdin, events out on stdout,
one JSON object a line.

    requests                                    events
    {"op": "run", "id", "mode", "text",         {"t": "ready", ...}     the model is loaded
     "width", "force", "new"}                   {"t": "fatal", "error"} it could not be
    {"op": "complete", "id", "text"}            {"t": "more", "id"}     the source is unfinished
    {"op": "list", "id", "what"}                {"t": "start", "id"}    the command runs
    {"op": "interrupt"}                         {"t": "out", "s", "err"}
    {"op": "input", "text"}                     {"t": "tokens", "rows", "count"}
    {"op": "exit"}                              {"t": "input"}          the command reads a line
                                                {"t": "done", "id", "quit", "prompts", "stored"}
                                                {"t": "completions", "id", "start", "items"}

``mode``: "command", "instruct" or "chat"; ``new``: the message starts a
conversation (CHAT mode was entered anew).

Everything the process prints (``sys.stdout``, ``sys.stderr``) becomes ``out``
events, in order with the others. What is written to the file descriptors
directly, by a library or a child process, leaves on the stderr pipe instead.
"""
from __future__ import annotations

import io
import json
import os
import queue
import signal
import sys
import threading
import traceback
from typing import Callable, List, Optional

from .editor import fragment, is_complete


class Channel:
    """The two directions of the protocol. Events are written by one thread, so
    they leave in the order they were sent, and text printed in pieces leaves
    as one event."""

    def __init__(self, stdin=None, stdout=None):
        if stdout is None:
            stdout = os.fdopen(os.dup(1), "wb")
            os.dup2(2, 1)                       # what is written to fd 1 from now on is not protocol
        self._in = stdin if stdin is not None else os.fdopen(os.dup(0), "rb")
        self._out = stdout
        self._pending: List[dict] = []
        self._wake = threading.Condition()
        self._closed = False
        self.requests: "queue.Queue[dict]" = queue.Queue()
        self.replies: "queue.Queue[Optional[str]]" = queue.Queue()
        self.running = False                    # a command runs: an interrupt is meant for it
        self._main = threading.main_thread()
        self._writer = threading.Thread(target=self._write, name="witt-events", daemon=True)
        self._reader = threading.Thread(target=self._read, name="witt-requests", daemon=True)
        self._writer.start()
        self._reader.start()

    # -- out ---------------------------------------------------------------------------
    def send(self, event: dict) -> None:
        with self._wake:
            self._pending.append(event)
            self._wake.notify()

    def text(self, s: str, err: bool) -> None:
        if not s:
            return
        with self._wake:
            last = self._pending[-1] if self._pending else None
            if last is not None and last.get("t") == "out" and last["err"] == err:
                last["s"] += s
            else:
                self._pending.append({"t": "out", "s": s, "err": err})
            self._wake.notify()

    def _write(self) -> None:
        while True:
            with self._wake:
                while not self._pending and not self._closed:
                    self._wake.wait()
                events, self._pending = self._pending, []
                closed = self._closed
            try:
                for event in events:
                    self._out.write(json.dumps(event, ensure_ascii=False).encode("utf-8", "replace") + b"\n")
                self._out.flush()
            except (OSError, ValueError):       # the front end is gone
                os._exit(1)
            if closed and not events:
                return

    def close(self) -> None:
        with self._wake:
            self._closed = True
            self._wake.notify()
        self._writer.join(5)

    # -- in ----------------------------------------------------------------------------
    def _read(self) -> None:
        while True:
            try:
                line = self._in.readline()
            except (OSError, ValueError):
                line = b""
            if not line:                        # the front end is gone: stop what runs, and leave
                self.replies.put(None)
                self.requests.put({"op": "exit"})
                self.interrupt()
                return
            try:
                request = json.loads(line)
                op = request.get("op")
            except (ValueError, AttributeError):
                continue
            if op == "interrupt":
                self.interrupt()
            elif op == "input":
                self.replies.put(request.get("text"))
            else:
                self.requests.put(request)

    def interrupt(self) -> None:
        """A KeyboardInterrupt in the main thread, if a command is running."""
        if not self.running:
            return
        if hasattr(signal, "pthread_kill"):     # a real signal: it also ends a blocking call
            try:
                signal.pthread_kill(self._main.ident, signal.SIGINT)
                return
            except (OSError, ValueError):
                pass
        import _thread
        _thread.interrupt_main()


class Stream(io.TextIOBase):
    """``sys.stdout`` or ``sys.stderr``: what is written becomes ``out`` events."""

    def __init__(self, channel: Channel, err: bool):
        self._channel, self._err = channel, err

    encoding = "utf-8"
    errors = "replace"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return 2 if self._err else 1

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            raise TypeError(f"write() argument must be str, not {type(s).__name__}")
        self._channel.text(s, self._err)
        return len(s)


class Input(io.TextIOBase):
    """``sys.stdin``: a line is asked of the front end (``input()``, a debugger)."""

    def __init__(self, channel: Channel):
        self._channel = channel

    encoding = "utf-8"

    def readable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def readline(self, size: int = -1) -> str:
        self._channel.send({"t": "input"})
        text = self._channel.replies.get()
        return "" if text is None else text + "\n"

    def read(self, size: int = -1) -> str:
        return self.readline()


def describe(model) -> dict:
    spec = model.spec
    return {"t": "ready", "model": repr(model), "name": str(getattr(model, "path", "")),
            "engine": type(model.engine).__name__, "device": str(model.device),
            "layers": spec.n_layers, "hidden": spec.hidden_size, "pid": os.getpid()}


def serve(load: Callable[[], object], channel: Optional[Channel] = None) -> int:
    """Load the model, then answer requests until ``exit`` or the end of input."""
    from .repl import is_quit
    from .session import Quit, Session

    channel = channel or Channel()
    streams = sys.stdin, sys.stdout, sys.stderr
    sys.stdin, sys.stdout, sys.stderr = Input(channel), Stream(channel, False), Stream(channel, True)
    try:
        try:
            model = load()
        except BaseException as exc:            # also Ctrl+C and SystemExit: say why, then leave
            if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                traceback.print_exc()
            channel.send({"t": "fatal", "error": f"{type(exc).__name__}: {exc}"})
            return 1
        width = [80]
        session = Session(model, lambda view: channel.send(
            {"t": "tokens", "rows": view.rows(width[0]), "count": len(view)}))
        channel.send(describe(model))

        def run(request: dict) -> dict:
            text, done = request.get("text", ""), {"t": "done", "id": request.get("id"), "quit": False}
            width[0] = max(int(request.get("width") or 80), 2)
            if request.get("mode") in ("instruct", "chat"):
                channel.send({"t": "start", "id": done["id"]})
                try:
                    if request["mode"] == "instruct":
                        session.inspect(session.add_prompt(text))
                        done["stored"] = len(session.prompts) - 1
                    else:
                        if request.get("new"):
                            session.end_chat()
                        session.reply(text)
                except Exception as exc:
                    print(f"[!] Error processing prompt: {exc}", file=sys.stderr)
                return done
            if not request.get("force") and not is_complete(text):
                return {"t": "more", "id": done["id"]}
            channel.send({"t": "start", "id": done["id"]})
            if is_quit(text, session):
                done["quit"] = True
                return done
            try:
                session.execute(text.rstrip())
            except Quit:
                done["quit"] = True
            return done

        def listing(what: str) -> None:
            if what == "prompts":
                for i, p in enumerate(session.prompts):
                    print(f"prompts[{i}]  {len(p.token_ids)} tokens  {p.text!r}")
                if not session.prompts:
                    print("No prompts yet: type one in INSTRUCT or CHAT mode.")
            else:
                names = {k: v for k, v in session.variables.items()
                         if k not in ("m", "model", "tokenizer") and not callable(v)
                         and type(v).__name__ != "module"}
                for name in sorted(names):
                    shown = repr(names[name]).split("\n")[0]
                    print(f"{name}  {type(names[name]).__name__}  "
                          f"{shown[:60]}{'…' if len(shown) > 60 else ''}")
                if not names:
                    print("No variables yet.")

        while True:
            try:
                request = channel.requests.get()
            except KeyboardInterrupt:
                continue
            op, reply = request.get("op"), None
            if op == "exit":
                return 0
            channel.running = True
            try:
                if op == "run":
                    reply = {"t": "done", "id": request.get("id"), "quit": False}
                    reply = run(request)
                elif op == "list":
                    reply = {"t": "done", "id": request.get("id"), "quit": False}
                    channel.send({"t": "start", "id": request.get("id")})
                    listing(request.get("what", ""))
                elif op == "complete":
                    what = fragment(request.get("text", ""))
                    try:
                        items = session.complete(what) if what else []
                    except Exception:
                        items = []
                    typed = what.rpartition(".")[2] if "." in what else what
                    reply = {"t": "completions", "id": request.get("id"), "start": len(typed),
                             "items": items}
            except KeyboardInterrupt:           # one that arrived as the command ended
                print("KeyboardInterrupt", file=sys.stderr)
            except Exception:                   # a fault of this server, not of the command
                traceback.print_exc()
            finally:
                channel.running = False
            while reply is not None:
                try:
                    if reply["t"] == "done":
                        reply["prompts"] = len(session.prompts)
                    channel.send(reply)
                    if reply.get("quit"):
                        return 0
                    reply = None
                except KeyboardInterrupt:
                    pass
    finally:
        channel.close()
        sys.stdin, sys.stdout, sys.stderr = streams
