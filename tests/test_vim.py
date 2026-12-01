"""Vim keys in the REPL's input (``witt --vim``)."""
import os
import re
import sys

import vt
from test_cli import at_prompt, events, posix, repl_env
from witt.cli.editor import EXIT, INTERRUPT, SUBMIT, SWITCH
from witt.cli.vim import BAR, BLOCK, Register, VimEditor

ESC = "\x1b"


def vim(text="", keys="", python=False, history=None, register=None):
    """An editor that holds ``text`` (typed, then ESC: normal mode, the cursor
    on the first character), after ``keys``."""
    e = VimEditor(history if history is not None else [], python, None, register)
    e.insert(text)
    e.handle(("key", "esc"))
    e.cursor = 0
    e.result = feed(e, keys)
    return e


def feed(e, keys):
    """Type ``keys``; an ESC that does not start a sequence is the ESC key."""
    result = None
    for i, part in enumerate(re.split(r"\x1b(?!\[)", keys)):
        for event in ([("key", "esc")] if i else []) + events(part):
            result = e.handle(event)
    return result


def after(text, keys, **more):
    e = vim(text, keys, **more)
    return e.text, e.cursor


def test_escape_leaves_insert_mode_and_then_switches_the_repl_mode():
    e = VimEditor([], False)
    assert e.shape == BAR
    feed(e, "hello")                                    # it starts as the plain editor
    assert (e.text, e.normal) == ("hello", False)
    assert feed(e, ESC) is None and e.normal and e.shape == BLOCK
    assert e.cursor == 4                                # on the last character, not after it
    assert feed(e, "d") is None and feed(e, ESC) is None    # ESC drops half a command
    assert e.text == "hello"
    assert feed(e, ESC) == SWITCH
    assert feed(e, "\x03") == INTERRUPT and feed(e, "\r") == SUBMIT
    assert vim("", "\x04").result == EXIT and vim("x", "\x04").result is None


def test_moving():
    text = "foo.bar(baz, 12)  qux"
    cursor = lambda keys, start=0: (lambda e: (feed(e, keys), e.cursor)[1])(  # noqa: E731
        (lambda e: (setattr(e, "cursor", start), e)[1])(vim(text)))
    assert [cursor(k) for k in ("l", "3l", "$", "w", "2w", "W", "e", "E", "99l")] == [1, 3, 20, 3, 4, 13, 2, 11, 20]
    assert [cursor(k, 20) for k in ("h", "0", "b", "B", "2b", "3h", "99h")] == [19, 0, 18, 18, 15, 17, 0]
    assert [cursor(k) for k in ("fb", "2fb", "tb", "Fb", "fz;", "fa;", "fa;,", "tatb;")] == [4, 8, 3, 0, 10, 9, 5, 7]
    assert cursor("Fo", 8) == 2 and cursor("To", 8) == 3 and cursor("2Fo", 8) == 1
    assert cursor("\x1b[C\x1b[C\x1b[D") == 1 and cursor("\x1b[F") == 20 and cursor("\x1b[H", 9) == 0
    assert vim("  x", "^").cursor == 2
    lines = vim("ab\n  cdef\ng", "j")
    assert lines.cursor == 3                            # the column is kept
    assert (feed(lines, "lllj"), lines.cursor)[1] == 10 and (feed(lines, "gg"), lines.cursor)[1] == 0
    assert (feed(lines, "G"), lines.cursor)[1] == 10 and (feed(lines, "2G"), lines.cursor)[1] == 5
    assert (feed(lines, "kk$"), lines.cursor)[1] == 1


def test_deleting_changing_and_yanking():
    assert after("one two three", "dw") == ("two three", 0)
    assert after("one two three", "wd2w") == ("one ", 3)
    assert after("one two three", "2dw") == ("three", 0)
    assert after("one two three", "wD") == ("one ", 3)
    assert after("one two three", "$db") == ("one two e", 8)
    assert after("one two three", "wde") == ("one  three", 4)
    assert after("one two three", "dfw") == ("o three", 0)
    assert after("one two three", "dtw") == ("wo three", 0)
    assert after("one two three", "wd0") == ("two three", 0)
    assert after("one two three", "x") == ("ne two three", 0)
    assert after("one two three", "3x") == (" two three", 0)
    assert after("one two three", "wX") == ("onetwo three", 3)
    assert after("one two three", "dd") == ("", 0)
    assert after("a\nb\nc", "jdd") == ("a\nc", 2)
    assert after("a\nb\nc", "Gdd") == ("a\nb", 2)
    assert after("a\nb\nc", "dj") == ("c", 0)
    assert after("a\nb\nc", "2dd") == ("c", 0)
    assert after("a\nb\nc", "jdgg") == ("c", 0)
    assert after("ab\ncd", "dw") == ("\ncd", 0)         # dw stays on its line
    assert after("one two", "cwXY" + ESC) == ("XY two", 1)      # cw: to the end of the word
    assert after("a + b", "cwX" + ESC) == ("X + b", 0) and after("a b c", "c2wX" + ESC) == ("X c", 0)
    assert after("one two", "wcc new" + ESC) == (" new", 3)
    assert after("one two", "wCend" + ESC) == ("one end", 6)
    assert after("one two", "sX" + ESC) == ("Xne two", 0)
    assert after("a\nb", "Sx" + ESC) == ("x\nb", 0)
    assert after("one two", "rX") == ("Xne two", 0) and after("one two", "3r-") == ("--- two", 2)
    assert after("one two", "9rx") == ("one two", 0)    # not that many characters: nothing
    assert after("one Two", "5~") == ("ONE two", 5)
    assert after("a  \n   b\nc", "J") == ("a  b\nc", 3) and after("f(\n  x\n)", "3J") == ("f( x)", 4)
    e = vim("one two", "yw")
    assert (e.text, e.register.text) == ("one two", "one ")
    assert after("one two", "ywwP") == ("one one two", 7)
    assert after("one two", "yiwep") == ("oneone two", 5)
    assert after("one two", "xp") == ("noe two", 1)     # the classic swap
    assert after("a\nb", "yyjp") == ("a\nb\na", 4) and after("a\nb", "jyykP") == ("b\na\nb", 0)
    assert after("a\nb", "ddp") == ("b\na", 2) and after("ab", "yl3p") == ("aaaab", 3)
    assert after("a\nb", "Yjp") == ("a\nb\na", 4)


def test_text_objects():
    text = 'f(a, "b c", [1, {2}])'
    at = lambda start, keys: (lambda e: (setattr(e, "cursor", start), feed(e, keys), e.text)[2])(vim(text))  # noqa: E731
    assert at(6, 'di"') == 'f(a, "", [1, {2}])' and at(6, 'da"') == 'f(a, , [1, {2}])'
    assert at(0, 'di"') == 'f(a, "", [1, {2}])'         # the next one on the line
    assert at(3, "di(") == "f()" and at(3, "dib") == "f()" and at(3, "da)") == "f"
    assert at(13, "di[") == 'f(a, "b c", [])' and at(16, "di{") == 'f(a, "b c", [1, {}])'
    assert at(16, "da[") == 'f(a, "b c", )' and at(16, "di(") == "f()"
    assert at(1, "di(") == "f()" and at(20, "di(") == "f()"     # on the bracket itself
    assert at(0, "di<") == text                         # there is none: nothing happens
    assert after("one two  three", "wdiw") == ("one   three", 4)
    assert after("one two  three", "wdaw") == ("one three", 4)
    assert after("one two", "wdaw") == ("one", 2)       # the last word takes the blank before it
    assert after("a.b-c d", "diW") == (" d", 0) and after("a.b-c d", "diw") == (".b-c d", 0)
    assert after("one two", 'wciwX' + ESC) == ("one X", 4)
    assert after("x = 'a'", "fayi'$p")[0] == "x = 'a'a"


def test_inserting():
    assert after("ac", "ib" + ESC) == ("bac", 0)
    assert after("ac", "ab" + ESC) == ("abc", 1)
    assert after("  ac", "$I>" + ESC) == ("  >ac", 2)
    assert after("ac", "A!" + ESC) == ("ac!", 2)
    assert after("a\nc", "ob" + ESC) == ("a\nb\nc", 2)
    assert after("a\nc", "jOb" + ESC) == ("a\nb\nc", 2)
    assert after("    a", "ob" + ESC, python=True) == ("    a\n    b", 10)     # code keeps its indentation
    assert after("", "ix" + ESC) == ("x", 0)
    e = vim("with m:", "\r", python=True)               # Enter on an unfinished block: its next line
    assert (e.result, e.text, e.normal) == (None, "with m:\n    ", False)
    assert vim("1 + 1", "\r", python=True).result == SUBMIT
    e = vim("ab")
    e.handle(("paste", "X\nY"))
    assert e.text == "X Yab"


def test_undo_redo_and_repeat():
    e = vim("one two three", "dw")
    feed(e, "x")
    assert e.text == "wo three"
    feed(e, "u")
    assert e.text == "two three"
    feed(e, "u")
    assert e.text == "one two three"
    feed(e, "u")
    assert e.text == ""                                 # what was typed first
    feed(e, "u\x12")
    assert e.text == "one two three"
    feed(e, "\x12\x12\x12")
    assert e.text == "wo three"
    feed(e, "2u")
    assert e.text == "one two three"
    feed(e, "x")                                        # a change forgets what was undone
    feed(e, "\x12")
    assert e.text == "ne two three"
    assert after("one two three", "dw.") == ("three", 0)
    assert after("a b c d", "cwX" + ESC + "w.w.") == ("X X X d", 4)
    assert after("abc", "x..") == ("", 0)
    assert after("a b", "A!" + ESC + "0.") == ("a b!!", 4)
    assert after("a\nb\nc", "ox" + ESC + "j.") == ("a\nx\nb\nx\nc", 6)
    assert after("abc", "ylp.") == ("aaabc", 2)
    assert after("abc", ".") == ("abc", 0)              # nothing to repeat


def test_history_and_the_register_across_inputs():
    history, register = ["first", "se cond"], Register()
    e = vim("draft", "k", history=history, register=register)
    assert (e.text, e.cursor, e.normal) == ("se cond", 0, True)
    feed(e, "wyiwk")
    assert e.text == "first"
    feed(e, "jj")
    assert e.text == "draft"
    feed(e, "\x1b[A\x1b[A\x1b[B")                       # the arrows too
    assert e.text == "se cond"
    assert feed(e, "\r") == SUBMIT
    assert after("x ", "$p", register=register) == ("x cond", 5)        # yanked in an earlier input
    two = vim("a\nb", "jk", history=history)
    assert (two.text, two.cursor) == ("a\nb", 0)        # inside the text, k moves; then it recalls
    feed(two, "k")
    assert two.text == "se cond"


@posix
def test_vim_keys_in_the_repl(model_name):
    s = vt.Session([sys.executable, "-m", "witt", model_name, "--vim"], cols=60, rows=20, env=repl_env())
    try:
        s.wait_for(at_prompt(">>>"), timeout=180)
        assert s.screen.cursor_shape == 6               # inserting: a bar
        s.send("x = 1 + 22")
        s.wait_for(lambda sc: sc.lines[sc.r] == ">>> x = 1 + 22" and sc.c == 14)
        s.send(ESC)
        s.wait_for(lambda sc: sc.cursor_shape == 2 and sc.c == 13)      # normal: a block, on the last 2
        s.send("0wwcw40" + ESC)                         # change the 1 to 40
        s.wait_for(lambda sc: sc.lines[sc.r] == ">>> x = 40 + 22" and sc.c == 9 and sc.cursor_shape == 2)
        s.send("\r")
        s.wait_for(at_prompt(">>>"))
        assert s.screen.cursor_shape == 6               # a new input starts inserting
        s.send("x\r")
        s.wait_for("\n>>> x\n62\n>>>")
        s.send(ESC + "kk")                              # the history, from normal mode
        s.wait_for(lambda sc: sc.lines[sc.r] == ">>> x = 40 + 22" and sc.c == 4)
        s.send("$x.Ax" + ESC + "0D")                    # ... edited, then emptied
        s.wait_for(lambda sc: sc.lines[sc.r] == ">>>" and sc.cursor_shape == 2)
        s.send(ESC)                                     # ESC in normal mode: the other REPL mode
        s.wait_for(at_prompt(">"))
        s.send("a b" + ESC + "yiwA " + ESC + "p\r")
        s.wait_for("\n> a b b\na b b\n")              # the b under the cursor, yanked and put
        s.send("\x04")
        assert s.close() == 0
        assert "\x1b[0 q" in s.raw[-40:]                # the cursor is left as it was found
    finally:
        try:
            os.kill(s.pid, 9)
        except ProcessLookupError:
            pass


@posix
def test_vim_keys_full_screen(model_name):
    s = vt.Session([sys.executable, "-m", "witt", model_name, "--screen"], cols=60, rows=16,
                   env=repl_env(WITT_VIM="1"))
    try:
        s.wait_for(lambda sc: sc.alternate and sc.lines[sc.r] == ">>>", timeout=180)
        s.send("1 + 1" + ESC)
        s.wait_for(lambda sc: sc.cursor_shape == 2 and sc.lines[sc.r] == ">>> 1 + 1" and sc.c == 8)
        s.send("r5\r")
        s.wait_for(lambda sc: ">>> 1 + 5" in sc.lines and "6" in sc.lines)
        s.send("\x04")
        assert s.close() == 0
        assert not s.screen.alternate and s.screen.cursor_shape == 0
    finally:
        try:
            os.kill(s.pid, 9)
        except ProcessLookupError:
            pass
