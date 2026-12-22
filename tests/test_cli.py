"""The REPL (witt/cli): its parts without a terminal, then the whole of it in a
pseudo-terminal whose screen the tests read (tests/vt.py)."""
import io
import os
import random
import re
import sys

import pytest

from witt.cli.editor import EXIT, INTERRUPT, SUBMIT, SWITCH, Editor, fragment, is_complete
from witt.cli.keys import read_event
from witt.cli.screen import Screen, layout_input
from witt.cli.tokens import TokenView, pieces
from witt.cli.width import clean, text_width, wrap

import vt
from conftest import made_to_say

SGR = re.compile(r"\x1b\[[0-9;]*m")


# -- width ---------------------------------------------------------------------------
def test_width_is_counted_in_cells():
    assert text_width("abc") == 3
    assert text_width("中国") == 4                    # wide
    assert text_width("e\u0301") == 1                # a combining accent
    assert text_width("🙂") == 2
    assert wrap("abcdef", 4) == ["abcd", "ef"] and wrap("", 4) == [""]
    assert wrap("a中国b", 4) == ["a中", "国b"]         # a wide character never straddles rows
    assert all(text_width(r) <= 5 for r in wrap("中a国b中c国" * 3, 5))


def test_text_is_cleaned_before_it_is_put_on_a_row():
    assert clean("a\tb") == "a    b"
    assert clean("\x1b[31mred\x1b[0m") == "red"      # colours are dropped, not printed as junk
    assert clean("a\x07b") == "a\u2407b"             # a control character is shown, not obeyed
    assert clean("\x9b2Jx") == "\ufffd2Jx"            # nor is the one-character form of ESC [


# -- the token view ------------------------------------------------------------------
def test_tokens_are_marked_under_their_first_cell():
    view = TokenView(["The", " capital", " of", " Australia", " is"])
    assert view.rows(80) == ["The capital of Australia is",
                             "·  ·       ·  ·         ·"]
    # A token moves whole to the next row when it does not fit.
    assert view.rows(16) == ["The capital of", "·  ·       ·",
                             " Australia is", "·         ·"]


def test_token_rows_stay_aligned_for_wide_long_empty_and_newline_tokens():
    assert TokenView(["中国", "人", "a"]).rows(80) == ["中国人a", "·   · ·"]
    # A token longer than the row continues below; its marker is on its first row only.
    assert TokenView(["ab", "0123456789", "c"]).rows(6) == \
        ["ab", "·", "012345", "·", "6789c", "    ·"]
    # A token with no text still takes a cell, so later markers stay under their tokens.
    assert TokenView(["a", "", "b"]).rows(80) == ["a b", "···"]
    # A line break ends the row; the marker of a token that is only a break ends it too.
    assert TokenView(["a", "\n", "b", " c\nd"]).rows(80) == ["a", "··", "b c", "··", "d", ""]
    assert TokenView(["a", "\n\n", "b"]).rows(80) == ["a", "··", "", "", "b", "·"]
    assert TokenView(["x", "\t", "y"]).rows(80) == ["x    y", "··   ·"]
    # A token that takes no cell of its own (a joiner, an accent) is given one: one marker a token.
    assert TokenView(["I", " ", "❤", "\ufe0f", " you"]).rows(40)[1] == "·····"
    for width in range(2, 30):
        for row in TokenView(["中国", " naïve", "\n", "🙂🙂🙂", "", " end" * 5]).rows(width):
            assert text_width(row) <= width


def test_pieces_join_to_the_text(tokenizer):
    text = "The capital of 中国 is\n\tParis 🙂 naïve"
    ids = tokenizer(text)["input_ids"]
    got = pieces(tokenizer, ids)
    assert len(got) == len(ids)
    assert "".join(got).replace("\ufffd", "") == tokenizer.decode(ids)
    assert not any("Ġ" in g or "▁" in g for g in got)      # spaces, not the vocabulary's spelling


# -- keys ----------------------------------------------------------------------------
def events(data: str, lone_escape_at=(), later=False, alt=True):
    """Decode ``data`` as if typed at once; a read that has to wait gets nothing."""
    chars = list(data)
    ahead = [] if later else None

    def read(timeout):
        if not chars:
            return "" if timeout is None else None
        return chars.pop(0)
    out = []
    while chars or ahead:
        out.append(read_event(read, ahead, alt))
    return out


def test_keys_are_decoded():
    assert events("a\r") == [("char", "a"), ("key", "enter")]
    assert events("\x1b[A\x1b[B\x1b[C\x1b[D") == [("key", k) for k in ("up", "down", "right", "left")]
    assert events("\x1bOA\x1b[H\x1b[F\x1b[3~\x1b[5~\x1b[6~") == \
        [("key", k) for k in ("up", "home", "end", "delete", "pageup", "pagedown")]
    assert events("\x1b[1;5D\x1b[1;5C") == [("key", "word-left"), ("key", "word-right")]
    assert events("\x1b") == [("key", "esc")]                   # nothing follows: the mode switch
    assert events("\x03\x7f\t") == [("key", "ctrl-c"), ("key", "backspace"), ("key", "tab")]
    assert events("é中") == [("char", "é"), ("char", "中")]
    # The wheel, in both encodings; a click is not a key.
    assert events("\x1b[<64;10;5M\x1b[<65;10;5M") == [("scroll", 1), ("scroll", -1)]
    assert events("\x1b[M\x60\x21\x21\x1b[M\x61\x21\x21") == [("scroll", 1), ("scroll", -1)]
    assert events("\x1b[<0;3;4M\x1b[<0;3;4mx") == [("key", "unknown"), ("key", "unknown"), ("char", "x")]
    assert events("\x1b[200~a\r\nb\tc\x1b[201~z") == [("paste", "a\nb\tc"), ("char", "z")]
    assert events("\x1b[99;99Xq") == [("key", "unknown"), ("char", "q")]    # an unknown sequence is swallowed whole
    assert events("\x1b\x1b[Aq") == [("key", "unknown"), ("char", "q")]     # Alt+Up where Alt is Meta
    assert events("\x1b[[Aq") == [("key", "unknown"), ("char", "q")]        # F1 on the Linux console
    # With a place for what is read ahead, ESC and the key after it are both keys.
    assert events("\x1bkq\x1bOx\x1b[", later=True) == [
        ("key", "esc"), ("char", "k"), ("char", "q"), ("key", "esc"), ("char", "O"), ("char", "x"),
        ("key", "esc"), ("char", "[")]
    assert events("\x1bb\x1b\x7f\x1b[A\x1bOA", later=True) == [
        ("key", "word-left"), ("key", "ctrl-w"), ("key", "up"), ("key", "up")]
    assert events("\x1bb\x1b\x7f", later=True, alt=False) == [
        ("key", "esc"), ("char", "b"), ("key", "esc"), ("key", "backspace")]


# -- the editor ----------------------------------------------------------------------
def typed(editor, data):
    result = None
    for event in events(data):
        result = editor.handle(event)
    return result


def test_editing_a_line():
    e = Editor([], python=False)
    typed(e, "helo\x1b[Dl")
    assert (e.text, e.cursor) == ("hello", 4)
    typed(e, "\x1b[H>\x1b[F!\x7f")
    assert e.text == ">hello"
    typed(e, "\t")
    assert e.text == ">hello    " and e.cursor == 10                # a tab is four spaces, four positions
    typed(e, "\x17")                                                # Ctrl+W
    assert e.text == ">"
    typed(e, " a b\x1b[1;5D\x0b")                                   # word left, kill to the end
    assert e.text == "> a "
    assert typed(e, "\r") == SUBMIT
    assert typed(Editor([], False), "\x1b") == SWITCH
    assert typed(Editor([], False), "\x03") == INTERRUPT
    assert typed(Editor([], False), "\x04") == EXIT               # Ctrl+D on an empty line


def test_a_paste_is_one_line_for_a_prompt_and_keeps_its_lines_for_code():
    e = Editor([], python=False)
    typed(e, "\x1b[200~one\ntwo\tx\n\n\x1b[201~")
    assert e.text == "one two    x"
    e = Editor([], python=True)
    typed(e, "\x1b[200~for i in range(2):\n\tprint(i)\n\x1b[201~")
    assert e.text == "for i in range(2):\n    print(i)"


def test_history_keeps_the_line_being_typed():
    history = ["first", "second"]
    e = Editor(history, python=False)
    typed(e, "draft\x1b[A")
    assert e.text == "second"
    typed(e, "\x1b[A\x1b[A")
    assert e.text == "first"
    typed(e, "\x1b[B\x1b[B")
    assert e.text == "draft"
    typed(e, "\r")
    assert history == ["first", "second", "draft"]


def test_python_continues_until_the_statement_is_whole():
    assert is_complete("x = 1") and is_complete("for i in y: print(i)")
    assert not is_complete("with m:") and not is_complete("f(1,")
    assert not is_complete("with m:\n    p = 1")          # inside a block: a blank line ends it
    assert is_complete("with m:\n    p = 1\n")
    assert is_complete("x = (") is False and is_complete("x = )")       # an error runs, to be reported
    e = Editor([], python=True)
    assert typed(e, "with m:\r") is None
    assert e.text == "with m:\n    "                     # indented one level
    assert typed(e, "x = 1\r") is None
    assert e.text == "with m:\n    x = 1\n    "
    typed(e, "\x7f")                                      # backspace in the indentation: one level
    assert e.text == "with m:\n    x = 1\n"
    assert typed(e, "\r") == SUBMIT and e.text == "with m:\n    x = 1"
    e = Editor([], python=True)
    typed(e, "a = 1\x1b\rb = 2\x1b[A")                    # Alt+Enter; Up moves inside the text
    assert e.text == "a = 1\nb = 2" and e.cursor == 5


def test_tab_completes_names_and_attributes():
    assert fragment("x = p[-1][3].res") == "p[-1][3].res"
    assert fragment("print(foo.ba") == "foo.ba" and fragment("f(x).a") == ""
    assert fragment("a[f(1)].b") == ""                    # nothing is called to complete
    names = {"p[-1][3].res": ["resid_mid", "resid_post", "resid_pre"], "pri": ["print"],
             "tor": ["torch"], "x.": ["aa", "ab"]}
    e = Editor([], python=True, complete=lambda what: names.get(what, []))
    typed(e, "pri\t")
    assert e.text == "print"
    typed(e, "(p[-1][3].res\t")
    assert e.text == "print(p[-1][3].resid_" and e.hint == names["p[-1][3].res"]
    typed(e, "po")
    assert e.hint == []                                   # the candidates go with the next key
    e = Editor([], python=True, complete=lambda what: names.get(what, []))
    typed(e, "if x:\r\t")                                # at the start of a line, Tab indents
    assert e.text == "if x:\n        "
    e = Editor([], python=False, complete=lambda what: ["never"])
    typed(e, "a\t")
    assert e.text == "a    "                              # a prompt's Tab is four spaces


# -- the screen ----------------------------------------------------------------------
def test_the_input_wraps_and_the_cursor_follows():
    assert layout_input(">>> ", "... ", "abc", 3, 20) == ([">>> abc"], (0, 7))
    assert layout_input(">>> ", "... ", "abcdef", 6, 10) == ([">>> abcdef", ""], (1, 0))
    assert layout_input(">>> ", "... ", "abcdefgh", 2, 10) == ([">>> abcdef", "gh"], (0, 6))
    assert layout_input(">>> ", "... ", "a\nbc", 4, 10) == ([">>> a", "... bc"], (1, 6))
    assert layout_input("> ", "  ", "中国", 1, 10) == (["> 中国"], (0, 4))


class FakeTerminal:
    """A terminal that is the emulator: what is written is on its screen."""

    def __init__(self, cols, rows):
        self.vt = vt.Screen(cols, rows)
        self.written = 0

    def size(self):
        return self.vt.cols, self.vt.rows

    def write(self, data):
        self.written += len(data)
        self.vt.feed(data)


def shown(screen, terminal):
    """Draw, and check that the terminal shows exactly the frame."""
    screen.draw()
    rows, at = screen.frame(*terminal.size())
    want = [SGR.sub("", r).rstrip() for r in rows]
    want += [""] * (terminal.vt.rows - len(want))
    assert terminal.vt.lines == want
    assert terminal.vt.cursor_visible == (at is not None)
    if at is not None:
        assert (terminal.vt.r, terminal.vt.c) == at
    return terminal.vt.lines


def test_content_fills_from_the_top_then_the_newest_lines_show():
    t = FakeTerminal(20, 6)
    s = Screen(t)
    s.add("one\ntwo")
    s.set_input(">>> ", "... ", "x", 1)
    assert shown(s, t) == ["one", "two", ">>> x", "", "", ""]
    s.add("\n".join(f"line {i}" for i in range(10)))
    assert shown(s, t) == [f"line {i}" for i in range(5, 10)] + [">>> x"]


def test_scrolling_moves_the_window_and_says_how_far():
    t = FakeTerminal(30, 6)
    s = Screen(t)
    s.add("\n".join(f"line {i}" for i in range(20)))
    s.set_input(">>> ", "... ", "", 0)
    s.scroll(3)
    assert shown(s, t) == ["line 13", "line 14", "line 15", "line 16",
                           "── 3 more lines below ──", ">>>"]
    s.scroll(1000)                                   # no further than the oldest line
    assert shown(s, t)[0] == "line 0" and s.scroll_offset == 16
    s.scroll(-1000)
    assert shown(s, t) == [f"line {i}" for i in range(15, 20)] + [">>>"]
    s.scroll(2)
    s.add("new")                                     # new content shows the newest lines again
    assert shown(s, t)[-2:] == ["new", ">>>"] and s.scroll_offset == 0
    s.clear()
    s.add("short")
    s.scroll(5)                                      # nothing to scroll: no indicator
    assert shown(s, t) == ["short", ">>>", "", "", "", ""]


def test_a_resize_rewraps_text_and_tokens():
    t = FakeTerminal(40, 8)
    s = Screen(t)
    s.add("0123456789" * 3)
    s.add_tokens(TokenView(["The", " capital", " of", " Australia", " is"]))
    s.set_input("> ", "  ", "", 0)
    assert shown(s, t)[:3] == ["0123456789" * 3, "The capital of Australia is",
                               "·  ·       ·  ·         ·"]
    t.vt.resize(16, 8)
    assert shown(s, t) == ["0123456789012345", "67890123456789", "The capital of", "·  ·       ·",
                           " Australia is", "·         ·", ">", ""]


def test_unfinished_output_is_shown_and_a_carriage_return_restarts_it():
    from witt.cli.capture import Lines
    t = FakeTerminal(30, 5)
    s = Screen(t)
    out = Lines(s, lambda: None)
    out("loading 10%")
    assert shown(s, t)[0] == "loading 10%"
    out("\rloading 90%")
    assert shown(s, t)[0] == "loading 90%"
    out("\rdone\r\nnext")
    assert shown(s, t)[:2] == ["done", "next"]
    out.finish()
    out("a\nb\n")
    assert shown(s, t)[:4] == ["done", "next", "a", "b"]


def test_drawing_writes_only_what_changed():
    t = FakeTerminal(80, 30)
    s = Screen(t)
    s.add("\n".join(f"line {i} " + "x" * 60 for i in range(100)))
    s.set_input(">>> ", "... ", "", 0)
    shown(s, t)
    full = t.written
    t.written = 0
    s.set_input(">>> ", "... ", "a", 1)              # a key: one row
    shown(s, t)
    assert t.written < 60
    t.written = 0
    s.add("one more line")                           # output: the terminal scrolls, one row is new
    shown(s, t)
    assert t.written < 150 < full
    t.written = 0
    s.scroll(1)                                      # the wheel: a row at the top, the indicator
    shown(s, t)
    assert t.written < 250
    t.written = 0
    s.draw()                                         # nothing changed: nothing written
    assert t.written == 0


def test_any_sequence_of_changes_leaves_the_frame_on_the_terminal():
    rng = random.Random(0)
    words = ["tok", " 中国", "🙂", " naïve", "x" * 37, "", " a"]
    t = FakeTerminal(40, 12)
    s = Screen(t)
    text = ""
    for step in range(600):
        op = rng.randrange(9)
        if op == 0:
            s.add("\n".join("".join(rng.choices(words, k=rng.randrange(8)))
                            for _ in range(rng.randrange(1, 4))))
        elif op == 1:
            s.add_tokens(TokenView(rng.choices(words + ["\n"], k=rng.randrange(1, 30))))
        elif op == 2:
            s.scroll(rng.choice([1, 1, 1, -1, -1, 2, -3, 10, -10]))
        elif op == 3:
            text = "".join(rng.choices(words + ["\n"], k=rng.randrange(6)))
            s.set_input(">>> ", "... ", text, rng.randrange(len(text) + 1))
        elif op == 4:
            s.clear_input()
        elif op == 5:
            s.set_tail("".join(rng.choices(words, k=rng.randrange(4))))
        elif op == 6 and rng.random() < 0.3:
            t.vt.resize(rng.randrange(8, 60), rng.randrange(3, 20))
        elif op == 7:
            s.add("line")
        shown(s, t)


# -- CHAT mode --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def model(model_name):
    import witt
    m = witt.load(model_name, device="cpu")
    if getattr(m.tokenizer, "chat_template", None) is None:
        pytest.skip("no chat template")
    return m


@pytest.fixture
def session(model):
    from witt.cli.session import Session
    return Session(model, lambda view: None)


def test_a_text_is_printed_as_its_tokens_arrive(tokenizer, capsys):
    from witt.cli.session import Arriving
    text = "Hello  world, 你好 🙂 naïve\n  done"
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    show, printed = Arriving(tokenizer), []
    for k in range(1, len(ids) + 1):
        show(ids[:k], end=k == len(ids))
        printed.append(capsys.readouterr().out)
    assert "".join(printed) == text and "\ufffd" not in "".join(printed)
    assert len([p for p in printed if p]) > 8           # as it came, not at the end
    ids = tokenizer("a\x1b[2Jb\r\n\tc\x07", add_special_tokens=False)["input_ids"]
    Arriving(tokenizer)(ids, end=True)                  # nothing a model says controls the terminal
    assert capsys.readouterr().out == "ab\n\tc\u2407"


def test_chat_mode_keeps_one_conversation(session, capsys):
    s = session
    assert s.answer_tokens == 2048
    s.answer_tokens = 6
    s.reply("Hello there")
    out = capsys.readouterr().out
    c = s.prompts[0]
    assert len(s.prompts) == 1 and [m["role"] for m in c.chat_messages] == ["user", "assistant"]
    answer = c.chat_messages[1]["content"]
    printed = "".join(x if x in "\n\t" else clean(x) for x in re.split(r"([\n\t])", answer))
    assert answer and out.startswith(printed) and "[cut after 6 tokens: env.answer_tokens]" in out
    s.reply("And then?")                                # the same conversation: one entry
    assert len(s.prompts) == 1 and s.prompts[0] is not c and len(s.prompts[0].chat_messages) == 4
    s.end_chat()
    s.reply("Something else")
    assert len(s.prompts) == 2 and len(s.prompts[1].chat_messages) == 2

    before = s.prompts[1]                               # a turn that is interrupted changes nothing
    real = s.model.executor.forward.execute

    def interrupted(requests, **kw):
        raise KeyboardInterrupt
    s.model.executor.forward.execute = interrupted
    try:
        with pytest.raises(KeyboardInterrupt):
            s.reply("Wait")
    finally:
        s.model.executor.forward.execute = real
    assert s.prompts[1] is before and "[this turn is not kept]" in capsys.readouterr().out
    s.reply("Go on")
    assert [m["content"] for m in s.prompts[1].chat_messages][::2] == ["Something else", "Go on"]


def test_an_answer_that_ends_is_not_cut(session, capsys, monkeypatch):
    """The answer is printed without the token it ended with, and without a note."""
    s = session
    m, tok, real = s.model, s.tokenizer, s.model.chat

    def spoken(messages, **kw):
        c = real(messages, **kw)
        made_to_say(m, c, "The capital is Canberra.")
        return c
    monkeypatch.setattr(m, "chat", spoken)
    s.reply("What is the capital of Australia?")
    assert capsys.readouterr().out == "The capital is Canberra.\n"
    c = s.prompts[0]
    assert c.chat_messages[1]["content"] == "The capital is Canberra."
    assert tok.decode(c.token_ids[c.assistant[0].start:c.assistant[0].stop]) == "The capital is Canberra."


def test_chat_lines_without_a_terminal(model, capsys):
    from witt.cli.repl import run_plain
    from witt.cli.session import Session
    script = ("env.answer_tokens = 4\nchat> Hello\nchat> And then?\n[len(p.chat_messages) for p in prompts]\n"
              "chat> Something else\n> a prompt\nchat> A third\n[type(p).__name__ for p in prompts]\n")
    run_plain(model, stdin=io.StringIO(script), width=80)
    out = capsys.readouterr().out
    assert "[4]\n" in out                               # two turns, one conversation
    assert "['Chat', 'Chat', 'Prompt', 'Chat']\n" in out          # any other line ends it
    assert Session.answer_tokens == 2048


# -- the whole REPL, in a pseudo-terminal ----------------------------------------------
posix = pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")


def repl_env(**more):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return {"PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "CUDA_VISIBLE_DEVICES": "", "WITT_HISTORY": "", "NO_COLOR": "1", **more}


@pytest.fixture
def repl(model_name):
    session = vt.Session([sys.executable, "-m", "witt", model_name, "--screen"], cols=60, rows=16,
                         env=repl_env())
    session.wait_for(lambda sc: sc.alternate and sc.lines[sc.r] == ">>>", timeout=180, what="the prompt")
    yield session
    if session.pid:
        try:
            os.kill(session.pid, 9)
            os.waitpid(session.pid, 0)
        except (ProcessLookupError, ChildProcessError):
            pass


def at_prompt(label):
    return lambda sc: sc.cursor_visible and sc.lines[sc.r] == label and sc.c == len(label) + 1


@posix
def test_repl_session(repl):
    s = repl
    assert s.screen.lines[:2] == ["Starting in COMMAND mode. Press ESC to switch modes.",
                                  "Type 'help' in COMMAND mode for available commands."]
    s.send("1 + 1\r")
    s.wait_for("\n2\n>>>")
    # INSTRUCT mode: a prompt is stored and shown token by token.
    s.send("\x1b")
    s.wait_for(at_prompt(">"))
    s.send("The capital of Australia is\r")
    s.wait_for("> The capital of Australia is\nThe capital of Australia is\n·  ·       ·  ·         ·\n>")
    s.send("\x1b")
    s.wait_for(at_prompt("chat>"))
    s.send("\x1b")
    s.wait_for(at_prompt(">>>"))
    # Activations are tensors; `with m:` is in force; a block spans lines.
    s.send("p = prompts[0]; p[-1][3].resid_post.shape\r")
    s.wait_for("torch.Size([")
    s.send("for i in range(40):\r")
    s.wait_for("...")
    s.send("print('line', i, witt.current() is m)\r\r")
    s.wait_for("line 39 True\n>>>")
    assert s.screen.lines[-2:] == ["line 39 True", ">>>"]
    # The wheel scrolls a line at a time; typing a command returns to the newest lines.
    s.send("\x1b[<64;5;5M" * 3)
    s.wait_for("── 3 more lines below ──\n>>>")
    assert s.screen.lines[-3] == "line 36 True"
    s.send("\x1b[<65;5;5M")
    s.wait_for("── 2 more lines below ──")
    # A resize redraws at the new size, still scrolled.
    s.resize(40, 10)
    s.wait_for(lambda sc: sc.lines[-2:] == ["── 2 more lines below ──", ">>>"] and sc.lines[0] == "line 30 True")
    s.send("1/0\r")
    s.wait_for("ZeroDivisionError: division by zero\n>>>")
    assert "witt/cli" not in s.screen.text            # the user's frames only
    s.send("中国 = 'wide'; 中国\r")
    s.wait_for("'wide'\n>>>")
    s.send("q\r")
    assert s.close() == 0
    assert not s.screen.alternate and s.screen.cursor_visible
    assert s.raw.rstrip().endswith("\x1b[?1049l")     # mouse and paste modes are off again
    for mode in ("?2004l", "?1006l", "?1000l"):
        assert mode in s.raw[-80:]


@posix
def test_repl_output_from_anywhere_and_interrupts(repl):
    s = repl
    # Output written past sys.stdout (a child process, a C library) is content too.
    s.send("import os, sys; os.write(2, b'raw stderr\\n'); os.system('echo from a child')\r")
    s.wait_for("raw stderr\nfrom a child\n0\n>>>")
    # Ctrl+C interrupts a running command and the session goes on; so does a second one.
    s.send("import time; time.sleep(60)\r")
    s.pump(1.0)
    s.send("\x03")
    s.wait_for("KeyboardInterrupt\n>>>", timeout=20)
    s.send("\x03")
    s.wait_for("KeyboardInterrupt\nKeyboardInterrupt\n>>>")
    # Ctrl+\\ while a command runs is a key, not the end of the process.
    s.send("time.sleep(1.5); print('still here')\r")
    s.pump(0.5)
    s.send("\x1c")
    s.wait_for("still here\n>>>")
    # A command can read a line; a NUL in the output is shown and breaks nothing.
    s.send("input('name? ')\r")
    s.wait_for("name?")
    s.send("bob\r")
    s.wait_for("'bob'\n>>>")
    s.send("print('a\\x00b'); inspect('x y')\r")
    s.wait_for("a\u2400b\nx y\n··\n>>>")
    s.send("help(len)\r")
    s.wait_for("Return the number of items in a container.")
    # A paste of several lines is one input; Enter on its blank line runs it.
    s.send("\x1b[200~def f(x):\n\treturn x * 2\n\x1b[201~")
    s.wait_for(">>> def f(x):\n...     return x * 2")
    s.send("\r\r")
    s.wait_for(at_prompt(">>>"))
    s.send("f(21)\r")
    s.wait_for("\n42\n>>>")
    # A long input wraps and the cursor follows it across rows.
    s.send("x = '" + "a" * 70 + "'")
    s.wait_for(lambda sc: sc.lines[sc.r] == "a" * 19 + "'" and sc.c == 20)
    s.send("\x1b[H")
    s.wait_for(lambda sc: sc.c == 4 and sc.lines[sc.r].startswith(">>> x = 'aaa"))
    # Ctrl+C at the prompt drops the line and the session goes on; Ctrl+D exits.
    s.send("\x03")
    s.wait_for("KeyboardInterrupt\n>>>")
    s.send("\x04")
    assert s.close() == 0
    assert not s.screen.alternate


@posix
def test_repl_inline_is_like_the_python_prompt(model_name, tmp_path):
    history = tmp_path / "history"
    s = vt.Session([sys.executable, "-m", "witt", model_name], cols=60, rows=30,
                   env=repl_env(WITT_HISTORY=str(history)))
    try:
        s.wait_for(at_prompt(">>>"), timeout=180)
        assert not s.screen.alternate                  # in the terminal as it is
        s.send("1 + 1\r")
        s.wait_for("\n>>> 1 + 1\n2\n>>>")
        s.send("env.answer_tokens = 3\r")
        s.wait_for(at_prompt(">>>"))
        s.send("\x1b")
        s.wait_for(at_prompt(">"))
        s.send("The capital of Australia is\r")
        s.wait_for("> The capital of Australia is\nThe capital of Australia is\n"
                   "·  ·       ·  ·         ·\n>")
        s.send("\x1b")                                 # a conversation: two turns, one more prompt
        s.wait_for(at_prompt("chat>"))
        s.send("Hi\r")
        s.wait_for("chat> Hi\n")
        s.wait_for("[cut after 3 tokens: env.answer_tokens]\nchat>")
        s.send("And?\r")
        s.wait_for("chat> And?\n")
        s.wait_for(lambda sc: at_prompt("chat>")(sc) and sc.text.count("[cut after 3 tokens") == 2)
        s.send("\x1b")
        s.wait_for(at_prompt(">>>"))
        s.send("len(prompts), len(prompts[-1].user)\r")
        s.wait_for("(2, 2)\n>>>")
        # Tab completes a module; the candidates show under the line until the next key.
        s.send("p = prompts[0]\r")
        s.wait_for(at_prompt(">>>"))
        s.send("p[-1][3].res\t")
        s.wait_for(">>> p[-1][3].resid_\nresid_mid  resid_post  resid_pre")
        assert (s.screen.lines[s.screen.r], s.screen.c) == (">>> p[-1][3].resid_", 19)
        s.send("po\t.shape\r")
        s.wait_for(">>> p[-1][3].resid_post.shape\ntorch.Size([")
        assert "resid_mid" not in s.screen.text
        # A block; `with m:` is how a line names the model.
        s.send("with m:\r")
        s.wait_for("...")
        s.send("x = witt.prompt('a b c')\r\r")
        s.wait_for(">>> with m:\n...     x = witt.prompt('a b c')\n>>>")
        # A long line wraps; Home goes back to its start; Ctrl+C drops it.
        s.send("y = '" + "a" * 70 + "'")
        s.wait_for(lambda sc: sc.lines[sc.r] == "a" * 19 + "'" and sc.c == 20)
        s.send("\x1b[H")
        s.wait_for(lambda sc: sc.c == 4 and sc.lines[sc.r].startswith(">>> y = 'aaa"))
        s.send("\x03")
        s.wait_for("a'\nKeyboardInterrupt\n>>>")
        # A command owns the terminal: it can ask for input, and Ctrl+C interrupts it.
        s.send("input('name? ')\r")
        s.wait_for("name?")
        s.send("bob\r")
        s.wait_for("name? bob\n'bob'\n>>>")
        s.send("import time; time.sleep(60)\r")
        s.pump(1.0)
        s.send("\x03")
        s.wait_for("KeyboardInterrupt\n>>>", timeout=20)
        # `q` leaves, unless it is a variable.
        s.send("q = 5\r")
        s.wait_for(at_prompt(">>>"))
        s.send("q\r")
        s.wait_for("\n5\n>>>")
        s.send("\x04")
        assert s.close() == 0
        assert s.raw.endswith("\x1b[?2004l")           # pastes are plain typing again
    finally:
        try:
            os.kill(s.pid, 9)
        except ProcessLookupError:
            pass
    import json
    saved = json.loads(history.read_text())
    assert saved["INSTRUCT"] == ["The capital of Australia is"] and saved["CHAT"] == ["Hi", "And?"]
    assert saved["COMMAND"][0] == "1 + 1" and {"p = prompts[0]", "q"} <= set(saved["COMMAND"])


def test_repl_without_a_terminal(model_name):
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.isdir(model_name):                    # a checkpoint directory, named from here:
        model_name = os.path.abspath(model_name)     # the process below starts in ``root``
    script = ("> The capital of Australia is\n"
              "len(prompts)\n"
              "with m:\n"
              "    q = witt.prompt('hi there')\n"
              "\n"
              "inspect(q)\n"
              "prompts = 3\n"
              "generate('hi there', 2)\n"
              "q\n")
    out = subprocess.run([sys.executable, "-m", "witt", model_name], input=script, text=True,
                         capture_output=True, timeout=300, cwd=root,
                         env={**os.environ, **repl_env(COLUMNS="80")})
    assert out.returncode == 0, out.stderr
    assert "\n> The capital of Australia is\nThe capital of Australia is\n·  ·       ·  ·         ·\n" in out.stdout
    assert re.search(r">>> generate\('hi there', 2\)\n['\"]hi there", out.stdout)
    assert ">>> len(prompts)\n1\n" in out.stdout
    assert "hi there\n· ·\n" in out.stdout
    assert "NameError: Cannot reassign protected variable 'prompts'" in out.stderr
    assert "\x1b" not in out.stdout                   # no escape sequences into a pipe
    out = subprocess.run([sys.executable, "-m", "witt", model_name, "--instruct"],
                         input="hi there\n", text=True, capture_output=True, timeout=300, cwd=root,
                         env={**os.environ, **repl_env(COLUMNS="80")})
    assert "hi there\n· ·\n" in out.stdout            # every line is a prompt
