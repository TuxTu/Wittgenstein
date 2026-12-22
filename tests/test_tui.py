"""The Node.js interface (``witt --tui``) and the protocol behind it."""
import json
import os
import shutil
import subprocess
import sys

import pytest

import vt
from test_cli import posix, repl_env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = os.environ.get("WITT_NODE") or shutil.which("node")
needs_node = pytest.mark.skipif(not NODE, reason="needs Node.js (on PATH, or as $WITT_NODE)")


# -- the session behind it: JSON lines in, JSON lines out ----------------------------------
def serve(model_name, requests):
    """Everything the session answers to ``requests``, and what it wrote besides."""
    done = subprocess.run(
        [sys.executable, "-m", "witt.cli", "--serve", model_name],
        input="".join(json.dumps(r) + "\n" for r in requests), capture_output=True, text=True,
        encoding="utf-8", env={**os.environ, **repl_env()}, timeout=600)
    return [json.loads(line) for line in done.stdout.splitlines()], done.stderr


def test_the_session_answers_in_json_lines(model_name):
    events, stray = serve(model_name, [
        {"op": "run", "id": 1, "mode": "instruct", "text": "The capital of France is", "width": 12},
        {"op": "run", "id": 2, "mode": "command", "text": "for i in range(2):"},
        {"op": "run", "id": 3, "mode": "command", "text": "p = prompts[0]\nprint(len(p.token_ids), end='')\n1 + 1"},
        {"op": "complete", "id": 4, "text": "x = p[-1][1].res"},
        {"op": "run", "id": 5, "mode": "command", "text": "1/0"},
        {"op": "run", "id": 6, "mode": "command", "text": "import os; os.write(1, b'raw'); input('name? ')"},
        {"op": "input", "text": "Ludwig"},
        {"op": "list", "id": 7, "what": "prompts"},
        {"op": "list", "id": 8, "what": "vars"},
        {"op": "run", "id": 9, "mode": "command", "text": "quit"},
        {"op": "run", "id": 10, "mode": "command", "text": "never run"},
    ])
    ready = next(i for i, e in enumerate(events) if e["t"] == "ready")
    assert events[ready]["layers"] > 0 and events[ready]["device"] == "cpu"
    assert all(e["t"] == "out" for e in events[:ready])             # what loading printed
    after = events[ready + 1:]

    def answer(i):
        """The events of request ``i``, the text it printed joined."""
        start = next(k for k, e in enumerate(after) if e.get("id") == i)
        end = next(k for k, e in enumerate(after) if e.get("id") == i and e["t"] != "start")
        out = [e for e in after[start:end + 1] if e["t"] == "out"]
        return after[start:end + 1], "".join(e["s"] for e in out), any(e["err"] for e in out)

    one, _, _ = answer(1)
    tokens = one[1]
    assert [e["t"] for e in one] == ["start", "tokens", "done"] and one[-1]["stored"] == 0
    assert tokens["count"] == len(tokens["rows"][0].split()) + 0 or tokens["count"] >= 1
    assert all(len(r) <= 12 for r in tokens["rows"]) and len(tokens["rows"]) > 2    # at the asked width
    assert answer(2)[0] == [{"t": "more", "id": 2}]                 # unfinished: not run
    three, text, err = answer(3)
    assert text == f"{tokens['count']}2\n" and not err and three[-1]["prompts"] == 1
    assert answer(4)[0] == [{"t": "completions", "id": 4, "start": 3,
                             "items": ["resid_mid", "resid_post", "resid_pre"]}]
    _, text, err = answer(5)
    assert err and text.startswith("Traceback") and "ZeroDivisionError" in text and "server.py" not in text
    six, text, _ = answer(6)
    assert [e["t"] for e in six if e["t"] != "out"] == ["start", "input", "done"]
    assert text == "name? 'Ludwig'\n" and stray == "raw"            # fd 1 is not the protocol
    assert answer(7)[1] == f"prompts[0]  {tokens['count']} tokens  'The capital of France is'\n"
    assert answer(8)[1].splitlines()[-1].startswith("p  Prompt  ")
    assert answer(9)[0][-1]["quit"] is True
    assert not any(e.get("id") == 10 for e in after)                # it left at quit


# -- the interface itself ------------------------------------------------------------------
@needs_node
def test_tui_units():
    done = subprocess.run([NODE, "--test", os.path.join(ROOT, "tests", "tui", "units.test.mjs")],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.fixture
def tui(model_name, tmp_path):
    session = vt.Session(
        [NODE, os.path.join(ROOT, "witt", "cli", "tui", "main.mjs"), model_name, "--python", sys.executable],
        cols=64, rows=20, env=repl_env(WITT_HISTORY=str(tmp_path / "history")))
    session.wait_for("COMMAND ·", timeout=180, what="the input box")
    yield session
    if session.pid:
        try:
            os.kill(session.pid, 9)
            os.waitpid(session.pid, 0)
        except (ProcessLookupError, ChildProcessError):
            pass


def boxed(text):
    """The input box holds ``text`` on the cursor's row."""
    return lambda sc: sc.cursor_visible and sc.lines[sc.r].startswith("│ " + text) \
        and sc.lines[sc.r].endswith("│") and any(l.startswith("╰") for l in sc.lines[sc.r + 1:])


@posix
@needs_node
def test_tui_session(tui, tmp_path):
    s = tui
    lines = s.screen.lines
    top = next(i for i, l in enumerate(lines) if l.startswith("╭"))
    assert lines[top + 1].startswith("│ ◆ witt") and "layers · d=" in lines[top + 2]
    assert all(len(l) < 64 for l in lines)                          # the last column stays free

    s.send("env.answer_tokens = 8\r")                               # (this model never ends an answer)
    s.wait_for(lambda sc: ">>> env.answer_tokens = 8" in sc.lines and boxed(">>> ")(sc))
    s.send("\x1b")                                                  # INSTRUCT: a prompt, by tokens
    s.wait_for("INSTRUCT ·")
    s.send("The capital of France is\r")
    s.wait_for(lambda sc: "prompts[0] · " in sc.text and "1 prompt" in sc.text)
    lines = s.screen.lines
    at = lines.index("> The capital of France is")
    assert lines[at + 1] == "  ⎿ The capital of France is"
    assert set(lines[at + 2]) == {" ", "·"} and lines[at + 2].index("·") == 4
    assert lines[at + 4] == ""

    s.send("\x1b")                                                  # CHAT: a conversation, one more prompt
    s.wait_for("CHAT ·")
    s.send("Hi\r")
    s.wait_for(lambda sc: "2 prompts" in sc.text and boxed("chat> ")(sc))
    assert "chat> Hi" in s.raw                                      # (a library's warnings may push it off the screen)
    s.send("\x1b")                                                  # COMMAND: Python
    s.wait_for("COMMAND ·")
    s.send("p = prompts[0]\r")
    s.wait_for(lambda sc: ">>> p = prompts[0]" in sc.lines)
    s.send("p[-1][1].res\t")                                        # Tab: as far as the names agree
    s.wait_for(lambda sc: boxed(">>> p[-1][1].resid_ ")(sc) and sc.lines[sc.r + 2].split() == ["resid_mid", "resid_post", "resid_pre"])
    s.send("po\t.shape\r")
    s.wait_for("  ⎿ torch.Size([")

    s.send("for i in range(3):\r")                                  # a block: continued, then run
    s.wait_for(boxed("...     "))
    s.send("print(i, '你好')\r")
    s.wait_for(boxed("...     "))
    s.send("\r")
    s.wait_for(lambda sc: "    2 你好" in sc.lines and boxed(">>> ")(sc))
    assert "  ⎿ 0 你好" in s.screen.lines

    s.send("import time\r")                                         # Ctrl+C interrupts the command
    s.wait_for(lambda sc: ">>> import time" in sc.lines)
    s.send("time.sleep(60)\r")
    s.wait_for(lambda sc: "Running…" in sc.text and not sc.cursor_visible)
    s.send("x")                                                     # not for the next input
    s.send("\x03")
    s.wait_for(lambda sc: "  ⎿ KeyboardInterrupt" in sc.lines and boxed(">>> ")(sc))

    s.send("name = input('name? ')\r")                              # the command reads a line
    s.wait_for(lambda sc: boxed("? ")(sc) and "  ⎿ name?" in sc.lines)
    s.send("Ludwig\r")
    s.wait_for(boxed(">>> "))
    s.send("name\r")
    s.wait_for("  ⎿ 'Ludwig'")

    s.send("/")                                                     # the commands
    s.wait_for("/prompts   the stored prompts")
    s.send("pr\t\r")
    s.wait_for("  ⎿ prompts[0]  ")
    s.send("\x1b[200~def f(x):\n    return x * 2\n\x1b[201~")       # a paste keeps its lines
    s.wait_for(lambda sc: boxed("...     return x * 2")(sc) and "│ >>> def f(x):" in sc.text)
    s.send("\r\r")
    s.wait_for(boxed(">>> "))
    s.send("f(21)\r")
    s.wait_for("  ⎿ 42")
    s.send("\x1b[A\x1b[A")                                          # history, a block as a whole
    s.wait_for(lambda sc: "│ >>> def f(x):" in sc.text and boxed("...     return x * 2")(sc))

    s.send("\x03")                                                  # Ctrl+C: clear; twice more: leave
    s.wait_for(boxed(">>> "))
    s.send("\x03")
    s.wait_for("Press Ctrl+C again to leave")
    s.send("\x03\x03")                                              # one more than it takes
    assert s.close() == 0
    assert s.screen.cursor_visible and "╭" not in s.screen.lines[s.screen.r]
    saved = json.loads((tmp_path / "history").read_text())
    assert saved["INSTRUCT"] == ["The capital of France is"] and saved["CHAT"] == ["Hi"]
    assert saved["COMMAND"][-3:] == ["/prompts", "def f(x):\n    return x * 2", "f(21)"]


@posix
@needs_node
def test_tui_says_why_it_cannot_start(tmp_path):
    s = vt.Session([NODE, os.path.join(ROOT, "witt", "cli", "tui", "main.mjs"), str(tmp_path / "no-model"),
                    "--python", sys.executable], cols=80, rows=20, env=repl_env())
    s.wait_for("witt could not start:", timeout=180)
    assert s.close() == 1
    assert s.screen.cursor_visible
