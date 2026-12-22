"""
The witt REPL: ``python -m witt [model]`` (or ``witt [model]`` once installed).

    >>> ESC                                  # to INSTRUCT mode
    > The capital of Australia is            # stored, and shown token by token
    The capital of Australia is
    ·  ·       ·  ·         ·
    > ESC                                    # to CHAT mode
    chat> And of Peru?                       # answered; the conversation is stored
    Lima.
    chat> ESC                                # back to COMMAND mode
    >>> p = prompts[0]
    >>> p[-1][3].resid_post.norm()
    >>> generate(p, 8)

It works like the Python prompt, in the terminal as it is; ``--screen`` gives a
full-screen interface instead. It needs only the standard library, and runs in
any terminal that understands escape sequences: Linux, macOS, and Windows 10
or later.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def tui(model_id: str, args) -> int:
    """Hand the terminal to the Node.js interface, which starts this program
    again as its session (``--serve``)."""
    import shutil
    import subprocess
    node = os.environ.get("WITT_NODE") or shutil.which("node")
    if not node:
        print("witt --tui needs Node.js 18 or later (https://nodejs.org); "
              "without it, run witt without --tui.", file=sys.stderr)
        return 2
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tui", "main.mjs")
    command = [node, script, model_id, "--python", sys.executable, "--engine", args.engine]
    if args.device:
        command += ["--device", args.device]
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    if args.instruct or args.chat:
        command.append("--chat" if args.chat else "--instruct")
    if os.name == "posix":
        sys.stdout.flush()
        os.execv(node, command)                 # the interface takes this process's place
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 130


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="witt", description="Inspect and edit the hidden "
                                     "states of a language model, interactively.")
    parser.add_argument("model", nargs="?", help=f"a Hugging Face model id or a checkpoint "
                        f"directory (asked for if omitted; default {DEFAULT_MODEL})")
    parser.add_argument("--engine", default="torch", choices=("torch", "sglang", "vllm"))
    parser.add_argument("--device", default=None, help="cuda, mps, cpu or auto (torch engine)")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="run the Python code a checkpoint brings along for its model")
    parser.add_argument("--instruct", action="store_true", help="start in INSTRUCT mode")
    parser.add_argument("--chat", action="store_true", help="start in CHAT mode")
    parser.add_argument("--screen", action="store_true",
                        help="full screen: content scrolled by the mouse wheel and "
                             "re-wrapped when the terminal is resized")
    parser.add_argument("--plain", action="store_true",
                        help="no terminal control at all: read lines, print results")
    parser.add_argument("--vim", action="store_true",
                        help="vim keys in the input: ESC for normal mode (also: WITT_VIM=1)")
    parser.add_argument("--tui", action="store_true",
                        help="the Node.js interface (needs Node.js 18 or later on PATH)")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    from .terminal import is_interactive, open_terminal
    plain = args.plain or not is_interactive()
    model_id = args.model
    if not model_id:
        if args.serve or plain and not sys.stdin.isatty():
            model_id = DEFAULT_MODEL
        else:
            try:
                model_id = input(f"Enter Model ID (default: {DEFAULT_MODEL}): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 130
            model_id = model_id or DEFAULT_MODEL

    from .repl import CHAT, COMMAND, INSTRUCT, run_inline, run_plain, run_screen
    mode = CHAT if args.chat else INSTRUCT if args.instruct else COMMAND
    vim = args.vim or os.environ.get("WITT_VIM", "0").lower() not in ("", "0", "no", "false")

    def load():
        import witt
        print(f"[-] Loading model: {model_id}...", flush=True)
        model = witt.load(model_id, engine=args.engine, device=args.device,
                          trust_remote_code=args.trust_remote_code)
        print(f"[+] Model loaded successfully on {model.device}", flush=True)
        return model

    if args.tui and not plain and not args.serve:
        return tui(model_id, args)
    if os.name == "posix":                      # leave the terminal as it was found
        def leave(signum, frame):
            raise SystemExit(128 + signum)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, leave)
    if args.serve:                              # the session, for a front end in another process
        from .server import serve
        return serve(load)
    try:
        if plain:
            run_plain(load(), mode)
            return 0
        if not args.screen:
            model = load()
            try:
                terminal = open_terminal()
            except OSError:
                run_plain(model, mode)
                return 0
            try:
                run_inline(model, terminal, mode, vim)
            finally:
                terminal.close()
            return 0
        from .capture import Capture
        terminal = open_terminal()
        # From here on nothing but the renderer writes to the terminal: the output of
        # this process and of every process it starts goes through the capture.
        capture = Capture(terminal.write)
        capture.start()
        try:
            run_screen(load(), terminal, capture, mode, vim)
        finally:
            capture.stop()
            terminal.close()
    except KeyboardInterrupt:
        print()
        return 130
    return 0
