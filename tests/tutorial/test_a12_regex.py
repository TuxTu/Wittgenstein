"""A12 extension (tutorial/12-monitor.md, part 2): regular expressions as triggers.

A compiled pattern (``re.compile(...)``) in ``when``, alone or in a list with
the other kinds, fires at a position whose token extends a match: some match
of ``pattern.finditer`` over the generated text up to and including this
token ends past the text before it. (A pattern can match text of any length,
so it searches all of it, not a window.)
"""
import re

import pytest

import witt
from witt.frontend.monitor import Event, _trigger


def _events(tok, toks):
    return [Event(0, 100 + k, k, toks[k], {}, 0.0, None, toks, tok) for k in range(len(toks))]


def _expected(tok, toks, pattern):
    out = []
    for k in range(len(toks)):
        full, before = tok.decode(toks[:k + 1]), len(tok.decode(toks[:k]))
        out.append(any(m.end() > before for m in pattern.finditer(full)))
    return out


@pytest.mark.parametrize("text,pattern", [
    ("Call 555 1234 or 911 now", r"\d+"),
    ("The year 1999 and the year 2024", r"year \d{4}"),
    ("Paris, paris, PARIS", r"(?i)paris"),
    ("nothing to see", r"\d"),
])
def test_a_pattern_fires_where_a_match_grows(fm, text, pattern):
    tok = fm.tokenizer
    toks = tok.encode(text, add_special_tokens=False)
    pat = re.compile(pattern)
    fires = _trigger(pat, tok)
    assert [fires(ev) for ev in _events(tok, toks)] == _expected(tok, toks, pat)


def test_patterns_mix_with_other_triggers(fm):
    tok = fm.tokenizer
    toks = tok.encode("Call 555 now, Paris", add_special_tokens=False)
    pat = re.compile(r"\d+")
    fires = _trigger([pat, " Paris", toks[0]], tok)
    want = [a or b or t == toks[0] for a, b, t in zip(_expected(tok, toks, pat),
                                                       _expected(tok, toks, re.compile(re.escape(" Paris"))),
                                                       toks)]
    assert [fires(ev) for ev in _events(tok, toks)] == want


def test_a_monitor_reports_where_the_pattern_matches(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    g = p.generate(12, temperature=1.0)
    pat = re.compile(r"[A-Z]")
    events = witt.monitor(g, when=pat, h=g[:][1].resid_post).run()
    toks = g.token_ids
    want = [k for k, hit in enumerate(_expected(fm.tokenizer, toks, pat)) if hit and k < len(g)]
    assert [ev.step for ev in events] == want
