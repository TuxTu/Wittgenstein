"""A12 (tutorial/12-monitor.md), rebuild checks: triggers, and rows into events."""
import pytest
import torch

import witt
from witt.frontend.monitor import Event, _trigger
from witt.wire import TOKENS


def _events(tok, toks):
    return [Event(0, 100 + k, k, toks[k], {}, 0.0, None, toks, tok) for k in range(len(toks))]


def _text_fires(tok, toks, text):
    """By definition: an occurrence (overlaps count) ends past the text before this token."""
    out = []
    for k in range(len(toks)):
        full, before = tok.decode(toks[:k + 1]), len(tok.decode(toks[:k]))
        out.append(any(full.startswith(text, i) and i + len(text) > before for i in range(len(full))))
    return out


def test_ids_callables_and_lists(fm):
    tok = fm.tokenizer
    toks = tok.encode("one two three two one", add_special_tokens=False)
    evs = _events(tok, toks)
    assert all(_trigger(None, tok)(ev) for ev in evs)
    assert [_trigger(toks[1], tok)(ev) for ev in evs] == [t == toks[1] for t in toks]
    assert [_trigger([toks[0], toks[2]], tok)(ev) for ev in evs] == [t in (toks[0], toks[2]) for t in toks]
    odd = lambda ev: ev.step % 2 == 1                                         # noqa: E731
    assert [_trigger(odd, tok)(ev) for ev in evs] == [k % 2 == 1 for k in range(len(toks))]
    mixed = _trigger([toks[0], odd], tok)
    assert [mixed(ev) for ev in evs] == [t == toks[0] or k % 2 == 1 for k, t in enumerate(toks)]
    with pytest.raises(TypeError):
        _trigger([1.5], tok)


@pytest.mark.parametrize("text,needle", [
    ("one two, one two one, two", " one"),
    ("Paris is in France. Paris!", "Paris"),
    ("a,,,,b,,c", ",,"),                   # overlapping occurrences
    ("hello world", "lo wo"),              # across a token boundary
    ("no match here", "Paris"),
])
def test_text_fires_where_an_occurrence_completes(fm, text, needle):
    tok = fm.tokenizer
    toks = tok.encode(text, add_special_tokens=False)
    fires = _trigger(needle, tok)
    assert [fires(ev) for ev in _events(tok, toks)] == _text_fires(tok, toks, needle)


def test_text_fires_however_the_model_spells_it(fm):
    """A model may spell a text in more tokens than encode(text) gives (here, one
    character per token): the window must be sized by characters, not tokens."""
    tok = fm.tokenizer
    text = "Ünïcödé Paris, 東京 and Paris again"
    toks = [t for ch in text for t in tok.encode(ch, add_special_tokens=False)]
    for needle in ("Paris", "東京", "cödé P"):
        fires = _trigger(needle, tok)
        assert [fires(ev) for ev in _events(tok, toks)] == _text_fires(tok, toks, needle), needle


def test_rows_become_one_event_per_generated_position(fm):
    p = fm.prompt("The Eiffel Tower is in")
    P, d = len(p), fm.spec.hidden_size
    g = p.generate(6)
    mon = witt.monitor(g, h=g[:][1].resid_post, n=g[:][1].resid_post.norm(dim=-1))
    (mb,) = mon._members
    (name,) = mb.captures
    seen = []
    mon._sink = seen.append

    def rows(positions, toks):
        pos = torch.tensor(positions)
        data = torch.arange(float(len(positions) * d)).reshape(-1, d) + 1000 * pos[:, None]
        return {name: (pos, data), TOKENS: (pos, torch.tensor(toks))}

    mon._deliver(mb.key, rows([P], [11]))
    mon._deliver(mb.key, rows([P + 1, P + 2], [12, 13]))
    mon._deliver(mb.key, rows([P + 2], [13]))                 # computed again: reported once
    mon._deliver(("nobody", 0, None), rows([P + 3], [14]))     # not a monitored generation
    assert [ev.step for ev in seen] == [0, 1, 2] and [ev.token for ev in seen] == [11, 12, 13]
    assert [ev.position for ev in seen] == [P, P + 1, P + 2]
    assert seen[2].token_ids == [11, 12, 13]
    assert seen[0].previous is None and seen[2].previous.step == 1
    assert torch.equal(seen[1]["h"], torch.arange(float(d)) + 1000 * (P + 1))
    assert torch.allclose(seen[1]["n"], seen[1]["h"].norm())
    assert mon.events == seen


def test_only_events_the_trigger_picks_are_reported(fm):
    p = fm.prompt("The Eiffel Tower is in")
    P, d = len(p), fm.spec.hidden_size
    g = p.generate(6)
    mon = witt.monitor(g, when=12, h=g[:][1].resid_post)
    (mb,) = mon._members
    (name,) = mb.captures
    pos = torch.tensor([P, P + 1, P + 2])
    mon._deliver(mb.key, {name: (pos, torch.zeros(3, d)), TOKENS: (pos, torch.tensor([11, 12, 13]))})
    assert [ev.step for ev in mon.events] == [1]
    assert mon.events[0].previous.step == 0                   # previous: reported or not
