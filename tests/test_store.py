"""Where hidden states are kept (witt/store.py, docs/frontend-design-record.md §5a):
one store, decoupled from the references; a read fills only the entries it
refers to, and of those only the blank ones; an edit blanks only its rectangle
(tokens >= T, layers >= L); prompts with the same tokens and the same edits
find the same entries; a reference keeps no numbers."""
import collections.abc
import contextlib
import dataclasses
import functools
import gc
import random

import pytest
import torch

import witt
from conftest import at
from witt import ir
from witt.compile import CaptureKey, State, capture_name, read_keys
from witt.execute import Executor
from witt.sheet import Filing, sheet_of
from witt.store import Store, _lacks, Capture
from witt.wire import Positions

TEXT = "The Eiffel Tower is in the city of"


@contextlib.contextmanager
def watching(fm):
    """What each run of the model is asked to return: a list of
    ``{capture name: positions}``, one per state that runs."""
    log, real = [], fm.executor._request

    def spy(st, prompts, evaluate, live=frozenset()):
        req = real(st, prompts, evaluate, live)
        if req is not None:                              # None: its records decide all it is read at
            log.append({capture_name(ck): str(r.positions) for r in req.program.reads for ck in read_keys(r)})
        return req

    fm.executor._request = spy
    try:
        yield log
    finally:
        fm.executor._request = real


def fresh(fm, ref) -> torch.Tensor:
    """A reference's value from a run of its own: nothing kept is used, every
    token is run, and every edit is applied."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(State, "tokens_needed", lambda self, n, spec: n)
        mp.setattr(State, "deepest_layer", lambda self, ops: fm.n_layers)
        return Executor(fm.spec, fm.engine, fm.engine).evaluate(fm._prompts, [ref._node]).values[0]


def same(fm, got, want) -> bool:
    """Equal up to the rounding two runs of different shapes have (their length,
    their batch), which goes with the size of the numbers added up: measured
    2e-6 of it, and 6e-5 on a model with linear attention, whose running state
    gathers more."""
    bound = 1e-5 if fm.spec.attn_layers is None else 1e-4
    return float((got - want).abs().max()) <= bound * max(1.0, float(want.abs().max()))


@contextlib.contextmanager
def requests(fm):
    """What each run of the model is sent: the backend requests, in order."""
    log, real = [], fm.executor._request

    def spy(*args):
        req = real(*args)
        if req is not None:
            log.append(req)
        return req

    fm.executor._request = spy
    try:
        yield log
    finally:
        fm.executor._request = real


def lengths(sent) -> list:
    return [len(req.input_ids) for req in sent]


def own(fm, tag: str):
    """A prompt no other test has made: nothing is kept for its tokens yet."""
    return fm.prompt(f"{TEXT} ({tag})")


# -- a read fills only the blank entries it refers to ---------------------------------------

def test_an_overlapping_read_fills_only_the_blank_entries(fm):
    p, store = own(fm, "overlap"), fm.executor.store
    one = fm.d_model * torch.empty(0, dtype=fm.dtype).element_size()
    gc.collect()
    with watching(fm) as runs:
        before = store.nbytes
        a = p[:3][1].resid_post.cpu()
        assert runs == [{"resid_post.1": "pos[0:3]"}] and store.nbytes - before == 3 * one
        b = p[2:4][1].resid_post.cpu()                       # token 2 is kept, token 3 is blank
        assert runs[1:] == [{"resid_post.1": "pos[3:4]"}] and store.nbytes - before == 4 * one
        assert torch.equal(a[2], b[0])                       # one entry, read twice
        p[[5, 1, 3]][1].resid_post.cpu()                     # of a list: only token 5 is blank
        assert runs[2:] == [{"resid_post.1": "pos[5:6]"}]
        c = p[[5, 1, 3]][1].resid_post.cpu()                 # in the order asked
        assert len(runs) == 3 and torch.equal(c[1], a[1]) and torch.equal(c[2], b[1])
        p[:6][1].resid_post.cpu()                            # tokens 0-3 and 5 are kept
        assert runs[3:] == [{"resid_post.1": "pos[4:5]"}]
        p[2][0:3].resid_post.cpu()                           # layer 1 of it is kept: 0 and 2 are not
        assert runs[4:] == [{"resid_post.0": "pos[2:3]", "resid_post.2": "pos[2:3]"}]
        assert store.nbytes - before == 8 * one              # exactly the entries referred to
    assert same(fm, c, fresh(fm, p[[5, 1, 3]][1].resid_post))


def test_a_value_of_several_layers_is_the_callers_own(fm):
    p = fm.prompt("The cat saw this.")
    h = p[:][:].resid_post
    a, first, again = witt.compute(h, h[0], p[:][:].resid_post)
    want = a.clone()
    a.zero_()                                              # it was handed over as it was put together
    assert torch.equal(first, want[0]) and torch.equal(again, want)
    assert torch.equal(witt.compute(h), want)              # the store's numbers are its own
    assert fm.last.values == []                            # the report of a run holds none


def test_part_of_a_vector_brings_the_vector(fm):
    """A look at some numbers of a vector, or at a reduction of it, fills its
    entry: the next look at that vector finds it there."""
    p, store = own(fm, "parts"), fm.executor.store
    size = torch.empty(0, dtype=fm.dtype).element_size()
    gc.collect()
    before, d = store.nbytes, fm.d_model
    one = p[-1][2].resid_post[3].item()
    assert store.nbytes - before == d * size                 # of one token, layer and module, and no more
    with watching(fm) as runs:
        h = p[-1][2].resid_post
        assert h[3].item() == one and h.cpu()[3].item() == one
        u = torch.randn(d)
        assert float(h @ u) == pytest.approx(float(h.cpu() @ u), rel=1e-4, abs=1e-4)
        assert h.topk(3)[1].tolist() == h.cpu().topk(3)[1].tolist()
        assert torch.equal(h[..., [5, 2]].cpu(), h.cpu()[[5, 2]])
        assert max(h) == h.cpu().max() and runs == []
    with watching(fm) as runs:                               # what takes the model's head runs, once
        h.lens()[7].item(), h.lens()[7].item()
        assert len(runs) == 1


def test_much_is_kept_as_the_part_that_was_read(fm, monkeypatch):
    """Where the whole vectors would be large (a sweep, rows of logits), only the
    part that was asked for is brought, and kept."""
    monkeypatch.setattr(witt.execute, "WHOLE_BYTES", 64)
    p, store = own(fm, "parts"), fm.executor.store
    size = torch.empty(0, dtype=fm.dtype).element_size()
    gc.collect()
    before = store.nbytes
    p[-1][2].resid_post[..., :8].cpu()
    assert store.nbytes - before == 8 * size
    ids = [3, 7, 11]
    z = p[-1].logits[..., ids].cpu()
    assert store.nbytes - before == (8 + len(ids)) * size    # three logits, not the vocabulary
    with watching(fm) as runs:
        assert torch.equal(p[-1].logits[..., ids].cpu(), z) and runs == []
    whole = p[:][2].resid_post.cpu()                         # some of it is kept as a part already
    with watching(fm) as runs:
        assert torch.equal(p[:][2].resid_post[..., :8].cpu(), whole[:, :8]) and runs == []


# -- an edit blanks only its rectangle -----------------------------------------------------------

def test_an_edit_blanks_only_its_rectangle(fm):
    p = own(fm, "rectangle")
    L, T = at(fm.spec, 0.5), 3
    n, layers = len(p), range(fm.n_layers)
    whole = p[:][:].resid_post.cpu()                         # every token, every layer
    p[T][L].resid_post += torch.ones(fm.d_model)
    with watching(fm) as runs:
        below = p[:][:L].resid_post.cpu()                    # lower layers: every token
        before = p[:T][:].resid_post.cpu()                   # earlier tokens: every layer
        assert runs == []
        assert torch.equal(below, whole[:, :L]) and torch.equal(before, whole[:T])
        inside = p[:][L:].resid_post.cpu()                   # reaches into the rectangle
        assert runs == [{f"resid_post.{l}": f"pos[{T}:{n}]" for l in layers[L:]}]   # only its blanks
    assert torch.equal(inside[:T], whole[:T, L:])            # the kept part of the read
    assert not torch.allclose(inside[T:], whole[T:, L:])     # the edited part
    assert same(fm, inside, fresh(fm, p[:][L:].resid_post))


def test_the_corner_of_an_edit_is_the_tensor_it_edits(fm):
    """``resid_pre[l]`` is ``resid_post[l-1]``: an edit of it reaches layer l-1."""
    p, L = own(fm, "alias"), at(fm.spec, 0.5)
    p[:][:].resid_post.cpu()
    p[2][L].resid_pre += torch.ones(fm.d_model)
    with watching(fm) as runs:
        p[:][L - 2].resid_post.cpu()
        assert runs == []
        got = p[:][L - 1].resid_post.cpu()                   # the edited tensor itself
        assert runs == [{f"resid_post.{L - 1}": f"pos[2:{len(p)}]"}]
    assert same(fm, got, fresh(fm, p[:][L - 1].resid_post))


def test_a_reference_made_before_an_edit_keeps_what_it_showed(fm):
    p, L = own(fm, "snapshot"), at(fm.spec, 0.5)
    h = p[-1][L + 1].resid_post
    was = h.cpu()
    p[-1][L].resid_post += 3 * torch.ones(fm.d_model)
    with watching(fm) as runs:
        assert torch.equal(h.cpu(), was) and runs == []      # as of the edits it saw: still kept
        now = p[-1][L + 1].resid_post.cpu()                  # made after: inside the rectangle
        assert len(runs) == 1 and not torch.allclose(now, was)
        assert torch.equal(h.cpu(), was) and len(runs) == 1  # both are kept, side by side


def test_edits_of_generated_tokens_leave_the_prompt_filled(fm):
    p, L = own(fm, "generated"), at(fm.spec, 0.5)
    whole = p[:][L:].resid_post.cpu()
    p[witt.GEN][L].resid_post += torch.ones(fm.d_model)      # steers what a generation produces
    with watching(fm) as runs:
        assert torch.equal(p[:][L:].resid_post.cpu(), whole) and runs == []


# -- a run ends at the last token its reads depend on ------------------------------------------

def test_a_run_ends_at_the_last_token_it_is_read_at(fm):
    """The rectangular rule read backwards: a unit at token T depends on the
    tokens <= T alone, so a run for it computes those and no more."""
    p, L, d = own(fm, "a run ends"), at(fm.spec, 0.5), fm.d_model
    n = len(p)
    p[1][0].resid_post += torch.ones(d)
    p[n - 2][0].resid_post *= 3.0                            # after what is read first: it changes nothing there
    with requests(fm) as sent:
        a = p[:3][L].resid_post.cpu()
        b = p[[4, 2]][L].mlp_out.cpu()
        c = p[-1][L].resid_post.cpu()
        assert lengths(sent) == [3, 5, n]
        witt.compute(p[0][L].attn_out, p[3][0].attn_out)     # one run: the last token of both
        assert lengths(sent[3:]) == [4]
    for got, ref in ((a, p[:3][L].resid_post), (b, p[[4, 2]][L].mlp_out), (c, p[-1][L].resid_post)):
        assert same(fm, got, fresh(fm, ref))


def test_a_run_computes_what_else_its_reads_depend_on(fm):
    p, L = own(fm, "a run ends later"), at(fm.spec, 0.5)
    n = len(p)
    with requests(fm) as sent:
        score = p[1:3].logits.next_logprob()                 # each scored by the token after it
        assert same(fm, score.cpu(), fresh(fm, score)) and lengths(sent) == [4]
        pattern = p[2][L].attn_pattern                       # as wide as the run: all of it
        assert pattern.cpu().shape == (fm.spec.n_heads, n) and lengths(sent[1:]) == [n]
        g = p.generate(4)
        g.token_ids
        first = g[0][L].resid_post.cpu()                     # a kept sample, replayed up to there
        assert lengths(sent[2:]) == [n, n + 1]
    twin = fm.prompt(p.token_ids + g.token_ids)              # its tokens, as a prompt of their own
    assert same(fm, first, twin[:][L].resid_post.cpu()[n])


def test_a_run_is_whole_where_its_length_matters(fm):
    p, L = own(fm, "whole runs"), at(fm.spec, 0.5)
    n = len(p)
    with requests(fm) as sent:
        v = torch.zeros(fm.d_model, requires_grad=True)      # an edit after what is read: gradient 0, not None
        q = p.clone()
        q[-1][0].resid_post += v
        q[0][L].resid_post.sum().backward()
        assert lengths(sent) == [n] and torch.equal(v.grad, torch.zeros(fm.d_model))
        spec = fm.executor.spec
        try:                                                 # rotary frequencies that depend on the length
            fm.executor.spec = dataclasses.replace(spec, rope_by_length=True)
            p[0][L].resid_post.cpu()
        finally:
            fm.executor.spec = spec
        assert lengths(sent[1:]) == [n]


def test_edits_deeper_than_what_is_read_are_not_sent(fm):
    """The same rule along the layers: they change nothing that is returned, so
    the run may end before them."""
    p, d = own(fm, "deeper edits"), fm.d_model
    last = fm.n_layers - 1
    for l in (0, 1, last):
        p[2][l].resid_post += torch.ones(d)
    with requests(fm) as sent:
        ref = p[:][1].attn_out
        assert same(fm, ref.cpu(), fresh(fm, ref))
        assert [[(o.layer, o.module) for o in r.program.ops] for r in sent] == [[(0, "resid_post"), (1, "resid_post")]]
        end = p[-1][last].resid_post
        assert same(fm, end.cpu(), fresh(fm, end)) and len(sent[1].program.ops) == 3


def test_an_operation_is_given_a_tensor_laid_out_as_its_shape_says(fm):
    """The layers of a read come first in the store, the tokens first in the front
    end. ``view``, and in-place operations through one, need the numbers in order."""
    p, d = own(fm, "laid out"), fm.d_model
    h = p[1:5][:3].resid_post
    kept = h.cpu()
    assert kept.is_contiguous() and torch.equal(h.view(-1, d).cpu(), kept.view(-1, d))
    assert torch.equal(h.permute(1, 0, 2).cpu(), kept.permute(1, 0, 2))
    one, two = witt.compute(h, h.view(-1))                   # the read itself, and an operation on it
    assert torch.equal(one, kept) and torch.equal(two, kept.view(-1))
    y, z = h * 1, kept * 1
    for t in (y, z):
        t.view(-1)[3 * d:5 * d].clamp_(-0.1, 0.1)
    assert torch.equal(y.cpu(), z) and torch.equal(h.cpu(), kept)
    assert torch.equal(p[3][:3].resid_post.view(-1).cpu(), kept[2].view(-1))


# -- what an edit's value reads ------------------------------------------------------------------

def test_an_edits_sources_are_asked_for_only_when_the_edited_prompt_runs(fm):
    p, q, r = (own(fm, f"sources {i}") for i in range(3))
    L, last = at(fm.spec, 0.5), fm.n_layers - 1
    q[1][0].resid_post = 2 * p[0][0].resid_post              # r's edit reads q, whose edit reads p
    r[2][L].resid_post = 3 * q[1][1].resid_post
    kept = r[:][L].resid_post.cpu()
    store, forget = fm.executor.store, lambda x: fm.executor.store.drop(x._ir_prompt.sheet.number)
    forget(p)
    forget(q)                                                # as if they had gone over the size limit
    with watching(fm) as runs:
        assert torch.equal(r[:][L].resid_post.cpu(), kept) and runs == []       # nothing of r is blank
        end = r[-1][last].resid_post
        got = end.cpu()                                      # r runs: q is needed, and for q, p
        assert [list(x) for x in runs] == [["resid_post.0"], ["resid_post.1"], [f"resid_post.{last}"]]
        assert same(fm, got, fresh(fm, end))
        forget(p)
        r[-1][last].mlp_out.cpu()                            # q's vector is kept: p is not asked for
        assert [list(x) for x in runs[3:]] == [[f"mlp_out.{last}"]]
        forget(q)
        both = witt.compute(r[-1][last].resid_post, q[3][0].resid_post)       # q for itself, not for r
        assert runs[4:] == [{"resid_post.0": "pos[0:1]"}, {"resid_post.0": "pos[3:4]"}]     # p for q's edit, q
        assert torch.equal(both[0], got)
    assert store.nbytes > 0


# -- the same tokens and the same edits: the same entries -------------------------------------

def test_a_clone_starts_with_what_is_kept(fm):
    p, L = own(fm, "clone"), at(fm.spec, 0.5)
    p[2][L].resid_post *= 2.0
    kept = p[:][L:].resid_post.cpu()
    q = p.clone()
    with watching(fm) as runs:
        assert torch.equal(q[:][L:].resid_post.cpu(), kept) and runs == []
        q[4][L].resid_post += torch.ones(fm.d_model)         # q alone has this edit
        mine = q[:][L:].resid_post.cpu()
        assert runs == [{f"resid_post.{l}": f"pos[4:{len(p)}]" for l in range(L, fm.n_layers)}]
        assert torch.equal(p[:][L:].resid_post.cpu(), kept) and len(runs) == 1   # p is as it was
    assert torch.equal(mine[:4], kept[:4]) and not torch.allclose(mine[4:], kept[4:])
    assert same(fm, mine, fresh(fm, q[:][L:].resid_post))


def test_a_clone_has_its_own_index_and_shares_the_vectors(fm):
    """Cloning copies the index and no vector; from then on each prompt adds
    to its own, and a vector goes with the last index that points at it."""
    store, L = fm.executor.store, at(fm.spec, 0.5)
    one = fm.d_model * torch.empty(0, dtype=fm.dtype).element_size()
    gc.collect()
    start = store.nbytes
    p = own(fm, "clone index")
    kept = p[:3][L].resid_post.cpu()
    base, versions = store.nbytes, len(store)
    q = p.clone()
    assert store.nbytes == base and len(store) == versions + 1       # one more line, the same vectors
    with watching(fm) as runs:
        assert torch.equal(q[:3][L].resid_post.cpu(), kept) and runs == []
        q[3:5][L].resid_post.cpu()                           # q adds two tokens: to its own index
        assert runs == [{f"resid_post.{L}": "pos[3:5]"}]
        assert store.nbytes == base + 5 * one                # q's five are its own now; p's three are as they were
        p[3:5][L].resid_post.cpu()                           # p does not have them
        assert runs[1:] == [{f"resid_post.{L}": "pos[3:5]"}]
        assert store.nbytes == start + 10 * one              # five each: the three they shared are gone
    del p
    gc.collect()                                             # q does not hold it: only q's own five are left
    assert store.nbytes == start + 5 * one and torch.equal(q[:3][L].resid_post.cpu(), kept)
    del q
    gc.collect()
    assert store.nbytes == start


def test_a_clone_takes_over_only_what_it_can_read(fm):
    """A version older than the state a clone is made from belongs to a
    reference only the parent has given out: it stays the parent's."""
    store, L, d = fm.executor.store, at(fm.spec, 0.5), fm.d_model
    p = own(fm, "clone readable")
    old = p[:][L].resid_post                                 # as of no edit
    was = old.cpu()
    p[2][L].resid_post += torch.ones(d)
    p[:][L].resid_post.cpu()                                 # time 1, from token 2 on
    p[2][L].resid_post += torch.ones(d)
    now = p[:][L].resid_post.cpu()                           # time 2, from token 2 on
    q = p.clone()
    times = lambda x: sorted(t for table in store._tables[x._ir_prompt.sheet.number].values()      # noqa: E731
                             for t in table.versions)
    assert times(p) == [0, 1, 2] and times(q) == [0, 2]      # tokens 0-1 are still at time 0
    with watching(fm) as runs:
        assert torch.equal(q[:][L].resid_post.cpu(), now) and torch.equal(old.cpu(), was) and runs == []


def test_a_search_over_clones_keeps_the_newest_alone(fm):
    """A loop that goes on from an edited clone each time: what it keeps does
    not grow with its steps, and the clones it left are gone."""
    store, L, d = fm.executor.store, at(fm.spec, 0.5), fm.d_model
    one = d * torch.empty(0, dtype=fm.dtype).element_size()
    gc.collect()
    start, alive = store.nbytes, len(fm._live)
    q, seen = own(fm, "a search"), []
    for step in range(12):
        q = q.clone()
        q[3][0].resid_post += 0.1 * torch.ones(d)
        q[:][L].resid_post.cpu()
        gc.collect()
        seen.append((store.nbytes - start) // one)
        assert len(fm._live) == alive + 1
    assert max(seen) <= 2 * len(q)                           # its version, and the tokens before the edit
    assert same(fm, q[:][L].resid_post.cpu(), fresh(fm, q[:][L].resid_post))


def test_an_edit_value_that_reads_the_parent_outlives_it(fm):
    p, L = own(fm, "clone reads parent"), at(fm.spec, 0.5)
    p[3][L].resid_post = 2 * p[1][0].resid_post              # reads p itself, before the edit
    q, want = p.clone(), 2 * p[1][0].resid_post.cpu()
    del p
    gc.collect()
    assert torch.allclose(q[3][L].resid_post.cpu(), want, atol=1e-6)
    assert same(fm, q[-1][-1].resid_post.cpu(), fresh(fm, q[-1][-1].resid_post))


def test_a_look_visits_only_the_prompts_it_involves(fm):
    """However many prompts are alive: the compiler looks up those a read
    names, and lists none."""
    p, q = own(fm, "looked up"), own(fm, "its source")
    others = [own(fm, f"bystander {i}") for i in range(5)]
    p[2][1].resid_post = q[1][0].resid_post
    asked = set()

    class Asked(collections.abc.Mapping):
        def __getitem__(self, key):
            asked.add(key)
            return fm._prompts[key]

        def __iter__(self):
            raise AssertionError("every prompt was visited")

        __len__ = __iter__

    ref = p[-1][2].resid_post
    got = Executor(fm.spec, fm.engine, fm.engine).evaluate(Asked(), [ref._node]).values[0]
    assert asked == {p.id, q.id} and len(others) == 5
    assert torch.allclose(got, ref.cpu(), atol=1e-6)


def test_a_prompt_and_its_clone_keep_their_own_time(fm):
    """After cloning, the next edit of each is its own time 1 + the shared
    ones: the same number, in tables of their own."""
    L, d = at(fm.spec, 0.5), fm.d_model
    p = own(fm, "clone time")
    p[1][L].resid_post += torch.ones(d)                      # time 1, both will have it
    shared = p[:][L].resid_post.cpu()
    q = p.clone()
    p[2][L].resid_post += torch.ones(d)                      # time 2 of p
    q[2][L].resid_post -= torch.ones(d)                      # time 2 of q: another edit
    with watching(fm) as runs:
        a, b = p[:][L].resid_post.cpu(), q[:][L].resid_post.cpu()
        assert [list(r.values()) for r in runs] == [[f"pos[2:{len(p)}]"]] * 2    # tokens 0-1: time 1, kept
    assert torch.equal(a[:2], shared[:2]) and torch.equal(b[:2], shared[:2])
    assert not torch.allclose(a[2:], b[2:])
    assert same(fm, a, fresh(fm, p[:][L].resid_post))
    assert same(fm, b, fresh(fm, q[:][L].resid_post))


def test_what_is_kept_goes_with_its_prompt(fm):
    """A prompt's tables are its own: the same text made into a prompt again
    is another prompt, with nothing kept."""
    store, L = fm.executor.store, at(fm.spec, 0.5)
    gc.collect()
    start = store.nbytes
    p = own(fm, "lifetime")
    p[:][L].resid_post.cpu()
    base = store.nbytes
    assert base > start
    q = p.clone()
    q[0][L].resid_post += torch.ones(fm.d_model)
    q[:][L].resid_post.cpu()                                 # q's edit reaches every token
    assert store.nbytes == 2 * base - start
    del q
    gc.collect()
    assert store.nbytes == base                              # q is gone: so is what was kept for it
    twin = own(fm, "lifetime")                               # the same text: another prompt
    with watching(fm) as runs:
        twin[:][L].resid_post.cpu()
        assert len(runs) == 1 and store.nbytes == 2 * base - start
    del p, twin
    gc.collect()
    assert store.nbytes == start


# -- a reference keeps no numbers ---------------------------------------------------------------

def test_a_reference_holds_no_numbers(fm):
    p, L = own(fm, "no numbers"), at(fm.spec, 0.5)
    h = p[:][L].resid_post
    a, b = h.cpu(), h.cpu()
    assert h._value is None                                  # read from the store each time
    assert torch.equal(a, b) and a is not b                  # each a tensor of the caller's
    a.zero_()
    assert torch.equal(h.cpu(), b)                           # changing it changes nothing kept
    view = h.detach()
    view.cpu()
    assert view._value is None                               # a view of an activation: the same
    n = h.norm()
    first = n.cpu()
    assert n._value is not None and n.cpu() is first         # a computed value is its own tensor
    with watching(fm) as runs:
        print(h), float(h[0, 0]), h.tolist(), witt.compute(h, h[1])
        assert runs == []


# -- the trace: the edits on the sheet, as written -----------------------------------------------

def test_every_edited_unit_has_its_trace(fm):
    """``p.edits`` is every record of the prompt; ``place.edits`` those that
    wrote the place, as of the edits it saw. One record an edit, whatever it
    covers; nothing a run does changes them."""
    p, L, d = own(fm, "trace"), at(fm.spec, 0.5), fm.d_model
    p[:][L].resid_post = torch.ones(d)                       # 1: every token
    h = p[2][L].resid_post                                   # made after one record
    p[2][L].resid_post = 2 * torch.ones(d)                   # 2: token 2
    p[4:][L].resid_post += torch.ones(d)                     # 3: tokens 4 on
    p[2][L + 1].resid_pre *= 2.0                             # 4: the same tensor as resid_post[L]
    assert [(e.number, e.op) for e in p.edits] == [(1, "set"), (2, "set"), (3, "add"), (4, "scale")]
    assert repr(p.edits[1]) == f"<edit 2: set {p.id}[2][{L}].resid_post: {p.tokens[2]!r}>"
    assert [e.number for e in p[2][L].resid_post.edits] == [1, 2, 4]
    assert [e.number for e in p[5][L].resid_post.edits] == [1, 3]
    assert [e.number for e in p[:][L].resid_post.edits] == [1, 2, 3, 4]      # of any of its units
    assert [e.number for e in h.edits] == [1]                # as of the record it saw
    assert p[2][L - 1].resid_post.edits == () and p[2][L].mlp_out.edits == ()
    assert h.cpu()[0] == 1.0 and p[2][L].resid_post.cpu()[0] == 4.0          # (1 -> 2) x 2
    q = p.clone()
    q[0][0].embed += torch.ones(d)
    assert len(q.edits) == 5 and len(p.edits) == 4           # a clone copies the records
    assert not hasattr(p[2][L], "edits") and not hasattr(h.norm(), "edits")
    assert len(p.generate(2).edits) == 4


# -- generations ----------------------------------------------------------------------------------

def test_a_generation_returns_only_its_blank_entries(fm):
    p, L = own(fm, "generation"), at(fm.spec, 0.5)
    g = p.generate(5)
    ids = g.token_ids
    P = len(p)
    with watching(fm) as runs:
        a = g[:2][L].resid_post.cpu()
        assert runs == [{f"resid_post.{L}": f"pos[{P}:{P + 2}]"}]
        b = g[1:4][L].resid_post.cpu()                       # replayed as a prefill of its tokens
        assert runs[1:] == [{f"resid_post.{L}": f"pos[{P + 2}:{P + 4}]"}]
        assert torch.equal(a[1], b[0]) and g.token_ids == ids    # sampled once


def test_a_generation_shares_its_prompts_vectors_and_keeps_its_own(fm):
    """A generation is an instance of its own: what it produced is filed under
    its own sequence, and the prompt's tokens under the prompt's, once."""
    p, L = own(fm, "generation shares"), at(fm.spec, 0.5)
    store, one, P = fm.executor.store, fm.d_model * torch.empty(0, dtype=fm.dtype).element_size(), None
    P = len(p)
    whole = p[:][L].resid_post.cpu()
    before = store.nbytes
    g, h = p.generate(4), p.generate(4)
    with watching(fm) as runs:
        a, b = witt.compute(p[:][L].resid_post, g[:][L].resid_post)
        assert runs == [{f"resid_post.{L}": f"pos[{P}:{P + 3}]"}]        # the prompt's are kept already
        assert torch.equal(a, whole) and store.nbytes - before == 3 * one
        c = h[:][L].resid_post.cpu()                         # another generation: its own vectors
        assert store.nbytes - before == 6 * one and c.shape == b.shape
    q = own(fm, "generation first")
    k = q.generate(4)
    witt.compute(q[:][L].resid_post, k[:][L].resid_post)     # the prompt's, computed by the generation
    with watching(fm) as runs:
        q[:][L].resid_post.cpu()
        assert runs == []                                    # ... are the prompt's own


#: Part of a vector, or a reduction of it, that its own numbers decide.
PARTS = {
    "one number": lambda h: h[..., 3], "a list": lambda h: h[..., [1, 2]], "a run": lambda h: h[..., 2:9],
    "along a direction": lambda h: h @ unit(h.shape[-1]), "the largest": lambda h: h.topk(2)[0],
}


@functools.cache
def unit(n):
    """A direction of length 1 (what a vector has along it is no larger than the
    vector, and so is its rounding). The same tensor each time: the same read."""
    return torch.full((n,), n ** -0.5)


@pytest.mark.parametrize("limit", [0, None])
@pytest.mark.parametrize("part", PARTS)
def test_part_of_a_vector_run_with_a_generation_is_the_prompts(fm, monkeypatch, part, limit):
    """The prompt's tokens may run as the start of a generation. What is read at
    them is the prompt's own there too, brought whole or as the part alone."""
    if limit is not None:
        monkeypatch.setattr(witt.execute, "WHOLE_BYTES", limit)
    p, L = own(fm, f"parts and generations {part} {limit}"), at(fm.spec, 0.5)
    p[2][0].resid_post += 1.0
    g = p.generate(3)

    def reads():
        return [PARTS[part](p[-1].logits), PARTS[part](p[1:4][L].resid_post), PARTS[part](g[:][L].resid_post)]

    got = witt.compute(*reads())
    with watching(fm) as runs:
        for value, again in zip(got, witt.compute(*reads())):
            assert torch.equal(value, again)
        assert runs == []                                    # all of it is kept, the prompt's as the prompt's
    q = p.clone()                                            # a prompt with the same edits, run without generating
    want = [PARTS[part](q[-1].logits.cpu().float()), PARTS[part](q[1:4][L].resid_post.cpu().float())]
    for value, other in zip(got, want):
        assert torch.allclose(value.float(), other, rtol=1e-3, atol=1e-3)
    assert torch.allclose(got[2].float(), PARTS[part](g[:][L].resid_post.cpu().float()), rtol=1e-3, atol=1e-3)


def test_the_score_of_the_next_token_is_the_generations(fm):
    """The last token of the prompt is scored by what the generation goes on with."""
    p = own(fm, "scores")
    g = p.generate(3)
    whole, tail = witt.compute(g.logprob(), p.logprob())
    assert whole.shape == (3,) and tail.shape == (len(p) - 1,)
    logp = p[:].logits.cpu().float().log_softmax(-1)
    follow = torch.tensor(p.token_ids[1:] + g.token_ids[:1])
    scored = logp[torch.arange(len(p)), follow]
    assert torch.allclose(tail.float(), scored[:-1], atol=1e-3)
    assert float(whole[0]) == pytest.approx(float(scored[-1]), abs=1e-3)


# -- the store, alone ------------------------------------------------------------------------------

def _prompt(n=8):
    return ir.Prompt("p", list(range(100, 100 + n)))


def test_where_a_unit_is_filed(fm):
    """The last edit whose rectangle contains (token, layer), from the corners alone."""
    p, spec = _prompt(), fm.spec
    sheet, prompts = sheet_of(p), {"p": p}
    v = torch.zeros(fm.d_model)
    p.patch(2, 3, "resid_post", "add", v)                    # A: corner (2, 3)
    p.patch(slice(4, 6), 1, "resid_post", "add", v)          # B: corner (4, 1)
    p.patch(-1, slice(2, 5), "mlp_out", "add", v)            # C: corner (7, 2)
    A, B, C = 1, 2, 3                                        # the time of an edit: its place in the order

    def filed(version, layer):
        return sheet.filed(version, layer, prompts, spec)

    assert [sheet.corner(i, prompts, spec) for i in range(3)] == [(2, 3), (4, 1), (7, 2)]
    assert filed(0, 5) == ((0, 0),)
    assert filed(1, 2) == ((0, 0),)                          # below A
    assert filed(1, 3) == ((0, 0), (2, A))
    assert filed(2, 5) == ((0, 0), (2, A), (4, B))           # B is newer
    assert filed(2, 2) == ((0, 0), (4, B))
    assert filed(3, 4) == ((0, 0), (2, A), (4, B), (7, C))
    assert filed(3, 1) == ((0, 0), (4, B))                   # C starts at layer 2
    p.patch(0, 0, "embed", "add", v)                         # D: everything
    assert filed(4, 0) == ((0, 4),)
    assert filed(3, 4) == ((0, 0), (2, A), (4, B), (7, C))   # as of three edits
    p.patch(slice(8, 8), 0, "embed", "add", v)               # an edit of no token reaches nothing
    assert filed(5, 3) == filed(4, 3)
    p.patch(3, 4, "resid_pre", "add", v)                     # resid_pre[4] is resid_post[3]
    assert sheet.corner(5, prompts, spec) == (3, 3)


def test_the_trace_of_a_unit(fm):
    """The records whose region contains the unit, in the order written."""
    p, spec = _prompt(), fm.spec
    sheet, prompts = sheet_of(p), {"p": p}
    v = torch.zeros(fm.d_model)
    p.patch(slice(0, 8), 3, "resid_post", "set", v)          # 1: every token of layer 3
    p.patch(2, 3, "resid_post", "set", v)                    # 2: token 2
    p.patch(slice(4, None), 3, "resid_post", "add", v)       # 3: tokens 4 on
    p.patch(2, 3, "mlp_out", "add", v)                       # 4: another module
    p.patch(2, 4, "resid_pre", "scale")                      # 5: resid_pre[4] is resid_post[3]

    def trace(tokens, layer=3, module="resid_post", version=5):
        return [i + 1 for i in sheet.trace(version, tokens, layer, module, prompts, spec)]

    assert trace(Positions.list([2])) == [1, 2, 5]
    assert trace(Positions.list([3])) == [1]
    assert trace(Positions.list([6])) == [1, 3]
    assert trace(Positions.range(0, 8)) == [1, 2, 3, 5]      # of several units: any of them
    assert trace(Positions.list([2]), version=2) == [1, 2]   # as of two records
    assert trace(Positions.list([2]), module="mlp_out") == [4]
    assert trace(Positions.list([2]), layer=4, module="resid_pre") == [1, 2, 5]   # the same tensor
    assert trace(Positions.list([2]), layer=2) == []
    assert [repr(r) for r in sheet.describe([1, 4])] == [
        "<edit 2: set p[2][3].resid_post>", "<edit 5: scale p[2][4].resid_pre>"]
    assert len(sheet.records) == 5                           # as written, whatever a run makes of them


class OneLayer:
    """A store, or a filing, asked for one layer at a time."""

    def __init__(self, of):
        self.of = of

    def blank(self, *args):
        *where, ck, need = args
        return self.of.blank(*where, (ck,), need).get(ck)

    def fill(self, *args):
        *where, ck, positions, rows = args
        self.of.fill(*where, (ck,), positions, rows[None])

    def read(self, *args):
        *where, ck, pos, what = args
        return self.of.read(*where, (ck,), pos, what)[0]

    def __getattr__(self, name):
        return getattr(self.of, name)

    def __len__(self):
        return len(self.of)


def test_blank_fill_and_read_across_edits(fm):
    p, d = _prompt(), fm.d_model
    store = OneLayer(Filing(Store(fm.spec), fm.spec))        # the index worked out, then the store
    p.patch(3, 2, "resid_post", "add", torch.zeros(d))
    prompts, key, ck = {"p": p}, ("p", 1, None), CaptureKey(4, "resid_post", None, None, False)
    store.adopt("p", p)
    rows = torch.arange(8.0)[:, None] * torch.ones(1, d)
    assert store.blank(prompts, p, key, ck, Positions.range(0, 8)) == Positions.range(0, 8)
    store.fill(prompts, p, key, ck, torch.arange(1, 6), rows[1:6])   # straddles the edit's first token
    assert len(store.store) == 2 and store.store.nbytes == 5 * d * 4
    assert store.blank(prompts, p, key, ck, Positions.range(1, 6)) is None
    assert store.blank(prompts, p, key, ck, Positions.range(0, 8)) == Positions.list([0, 6, 7])
    assert store.blank(prompts, p, key, ck, Positions.list([5, 0, 2])) == Positions.range(0, 1)
    got = store.read(prompts, p, key, ck, Positions.list([5, 1, 3, 2]), "x")
    assert got[:, 0].tolist() == [5.0, 1.0, 3.0, 2.0]        # across both, in the order asked
    assert store.read(prompts, p, key, ck, Positions.range(2, 5), "x")[:, 0].tolist() == [2.0, 3.0, 4.0]
    # As of no edit, tokens 1-2 are the same entries; tokens 3-5 were never kept.
    assert store.blank(prompts, p, ("p", 0, None), ck, Positions.range(1, 6)) == Positions.range(3, 6)
    with pytest.raises(witt.WittError, match="not computed"):
        store.read(prompts, p, ("p", 0, None), ck, Positions.range(1, 6), "x")
    store.fill(prompts, p, key, ck, torch.tensor([2, 6]), -rows[[2, 6]])    # token 2 again: kept as it was
    assert store.read(prompts, p, key, ck, Positions.list([2, 6]), "x")[:, 0].tolist() == [2.0, -6.0]
    store.forget("p")
    assert len(store.store) == 0 and store.store.nbytes == 0


def test_the_store_is_given_an_index_and_knows_nothing_else(fm):
    """A label is two numbers; the store does not ask what they are of."""
    store, d = OneLayer(Store(fm.spec)), 4
    ck = CaptureKey(2, "resid_post", None, None, False)
    rows = torch.arange(6.0)[:, None] * torch.ones(1, d)
    assert store.blank((7, 0), ck, Positions.range(0, 3)) == Positions.range(0, 3)
    store.fill((7, 0), ck, torch.arange(0, 3), rows[:3])
    store.fill((7, 2), ck, torch.arange(3, 6), rows[3:])     # the same number, a later time
    store.fill((8, 2), ck, torch.arange(0, 1), rows[:1])     # another number: its own time 2
    assert store.blank((7, 0), ck, Positions.range(1, 5)) == Positions.range(3, 5)
    assert store.read((7, 2), ck, Positions.list([5, 3]), "x")[:, 0].tolist() == [5.0, 3.0]
    assert store.blank((8, 2), ck, Positions.range(0, 6)) == Positions.range(1, 6)
    assert len(store) == 3
    store.drop(8)
    assert len(store) == 2 and store.blank((7, 0), ck, Positions.range(0, 3)) is None
    store.drop(7)
    assert len(store) == 0 and store.nbytes == 0


def test_a_copied_index_shares_its_vectors_until_it_is_added_to(fm):
    store, d = OneLayer(Store(fm.spec)), 4
    ck = CaptureKey(2, "resid_post", None, None, False)
    rows = torch.arange(8.0)[:, None] * torch.ones(1, d)
    store.fill((1, 0), ck, torch.arange(0, 3), rows[:3])
    store.fill((1, 1), ck, torch.arange(3, 5), rows[3:5])
    store.fill((1, 2), ck, torch.arange(5, 6), rows[5:6])
    size = store.nbytes
    store.copy(1, 2, lambda ck, time: (time, None) if time <= 1 else None)             # the index of times 0 and 1: no vector
    assert store.nbytes == size and len(store) == 5
    assert store.blank((2, 2), ck, Positions.range(5, 6)) == Positions.range(5, 6)     # time 2 was not taken over
    mine, theirs = store._tables[2][ck], store._tables[1][ck]
    assert mine is not theirs and mine.versions[0] == theirs.versions[0]    # lines of its own, the same tensor
    store.fill((2, 0), ck, torch.tensor([6]), rows[6:7])     # 2 adds a token: its version becomes its own
    assert theirs.lines() == [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 2)]           # 1 is as it was
    assert store.read((2, 0), ck, Positions.list([6, 0]), "x")[:, 0].tolist() == [6.0, 0.0]
    assert store.nbytes == size + 4 * d * 4                  # 2's version of time 0: four vectors of its own
    store.drop(1)
    assert store.nbytes == (4 + 2) * d * 4                   # time 1 is still pointed at by 2
    assert store.read((2, 1), ck, Positions.range(3, 5), "x")[:, 0].tolist() == [3.0, 4.0]
    store.drop(2)
    assert store.nbytes == 0 and not store._used and not store._tables


def test_the_first_tokens_of_an_index_are_taken_over(fm):
    """For a prompt that only begins as another does, and counts its edits
    differently: whole versions are shared, a part of one is a vector of its own."""
    store, d = OneLayer(Store(fm.spec)), 4
    ck = CaptureKey(2, "resid_post", None, None, False)
    rows = torch.arange(8.0)[:, None] * torch.ones(1, d)
    store.fill((1, 0), ck, torch.arange(0, 3), rows[:3].clone())
    store.fill((1, 2), ck, torch.arange(3, 6), rows[3:6].clone())
    store.copy(1, 2, lambda ck, time: ({0: 0, 2: 1}[time], 4))            # up to token 4; time 2 is its time 1
    mine = store._tables[2][ck].versions
    assert sorted(mine) == [0, 1] and mine[0] == store._tables[1][ck].versions[0]
    assert mine[1][0].positions.tolist() == [3] and mine[1][0].rows.untyped_storage().nbytes() == 4 * d
    store.copy(1, 2, lambda ck, time: (1, 6) if time == 2 else None)       # more of one it has: added to it
    assert store.read((2, 1), ck, Positions.range(3, 6), "x")[:, 0].tolist() == [3.0, 4.0, 5.0]
    store.copy(1, 3, lambda ck, time: (time, 0))                           # no token in common
    assert store.blank((3, 0), ck, Positions.range(0, 3)) == Positions.range(0, 3)
    store.drop(1)
    assert store.read((2, 0), ck, Positions.range(0, 3), "x")[:, 0].tolist() == [0.0, 1.0, 2.0]
    store.drop(2)
    assert len(store) == 0 and store.nbytes == 0 and not store._used and not store._tables


def test_a_table_is_sorted_by_token_then_by_time_newest_first(fm):
    """One item for a sequence, layer and module; the versions of a token are
    next to each other, the newest edit first."""
    store, d = OneLayer(Store(fm.spec)), 4
    ck = CaptureKey(2, "resid_post", None, None, False)
    rows = torch.arange(10.0)[:, None] * torch.ones(1, d)
    store.fill((1, 0), ck, torch.tensor([0, 1, 2, 3, 7]), rows[[0, 1, 2, 3, 7]])
    store.fill((1, 5), ck, torch.tensor([3, 4]), 10 + rows[[3, 4]])      # time 5
    store.fill((1, 9), ck, torch.tensor([7]), 20 + rows[[7]])           # time 9
    (number, tables), = store._tables.items()
    (key, table), = tables.items()
    assert number == 1 and key == ck and len(store) == 3
    lines = table.lines()
    assert lines == [(0, 0), (1, 0), (2, 0), (3, 5), (3, 0), (4, 5), (7, 9), (7, 0)]
    assert [float(table.vector(*line)[0]) for line in lines] == [0.0, 1.0, 2.0, 13.0, 3.0, 14.0, 27.0, 7.0]
    assert store.read((1, 0), ck, Positions.list([7, 3]), "x")[:, 0].tolist() == [7.0, 3.0]
    assert store.read((1, 5), ck, Positions.range(3, 5), "x")[:, 0].tolist() == [13.0, 14.0]
    assert store.blank((1, 9), ck, Positions.range(6, 9)) == Positions.list([6, 8])
    store._remove(table.versions[5][0])                      # one version goes; the others stay in place
    assert table.lines() == [(0, 0), (1, 0), (2, 0), (3, 0), (7, 9), (7, 0)]
    assert store.nbytes == 6 * d * 4 and store.blank((1, 5), ck, Positions.range(3, 5)) == Positions.range(3, 5)


def _at_layers(n, module="resid_post", cols=None):
    return tuple(CaptureKey(l, module, cols, None, False) for l in range(n))


def test_the_layers_of_a_read_are_one_tensor_until_they_differ(fm):
    """What a read of several layers returned is kept as it came, counted once,
    and used and dropped at once."""
    store, cks, d = Store(fm.spec), _at_layers(4), 3
    x = torch.randn(4, 6, d)                                 # 4 layers, 6 tokens
    one = lambda label: {id(t.versions[label[1]][0]) for t in store._tables[label[0]].values()}     # noqa: E731
    store.fill((1, 0), cks, torch.arange(2, 5), x[:, 2:5].clone())
    assert len(store) == 4 and store.nbytes == 4 * 3 * d * 4 and len(store._used) == len(one((1, 0))) == 1
    got = store.read((1, 0), cks, Positions.range(3, 5), "x")
    assert torch.equal(got, x[:, 3:5]) and got._base is not None                       # a view: nothing is copied
    assert torch.equal(store.read((1, 0), cks[1:3], Positions.list([4, 2]), "x"), x[1:3][:, [4, 2]])
    assert torch.equal(store.read((1, 0), cks[::-1], Positions.list([4]), "x"), x.flip(0)[:, 4:5])
    # All of them at one more token: still one tensor. The one before it is gone.
    assert store.blank((1, 0), cks, Positions.range(2, 6)) == dict.fromkeys(cks, Positions.range(5, 6))
    store.fill((1, 0), cks, torch.tensor([5]), x[:, 5:].clone())
    assert store.nbytes == 4 * 4 * d * 4 and len(store._used) == len(one((1, 0))) == 1
    # Two of them at another: those are a tensor of their own, the others stay.
    store.fill((1, 0), cks[1:3], torch.tensor([0]), x[1:3, :1].clone())
    assert store.nbytes == (4 * 4 + 2 * 5) * d * 4 and len(one((1, 0))) == 2
    assert store.blank((1, 0), cks, Positions.range(0, 3)) == {
        cks[0]: Positions.range(0, 2), cks[1]: Positions.range(1, 2), cks[2]: Positions.range(1, 2),
        cks[3]: Positions.range(0, 2)}
    assert torch.equal(store.read((1, 0), cks, Positions.range(2, 6), "x"), x[:, 2:6])  # from both
    # Layers kept already and layers that are not, in one fill.
    store.fill((1, 0), _at_layers(4) + (CaptureKey(4, "resid_post", None, None, False),), torch.tensor([1]),
               torch.cat([x, x[:1] + 1])[:, 1:2].clone())
    assert torch.equal(store.read((1, 0), cks, Positions.range(1, 6), "x"), x[:, 1:6]) and len(store) == 5
    store.drop(1)
    assert store.nbytes == 0 and not store._used and not store._tables


def test_the_layers_of_a_read_are_dropped_at_once_and_shared_by_a_copy(fm):
    d, x = 3, torch.randn(4, 2, 3)
    store, a, b = Store(fm.spec, limit=5 * 2 * d * 4), _at_layers(4), _at_layers(4, "mlp_out")
    tokens = Positions.range(0, 2)
    store.fill((1, 0), a, torch.arange(2), x.clone())
    store.copy(1, 2, lambda ck, time: (time, None) if ck.layer < 3 else None)         # a clone that reads three of them
    assert len(store) == 7 and store.nbytes == 4 * 2 * d * 4                         # the same vectors: counted once
    store.drop(1)
    assert store.nbytes == 4 * 2 * d * 4 and torch.equal(store.read((2, 0), a[:3], tokens, "x"), x[:3])
    store.fill((3, 0), b, torch.arange(2), -x)
    store.read((2, 0), a[1:2], tokens, "x")                  # one layer was used last: so were all of its read
    store.evict()
    assert store.blank((2, 0), a[:3], tokens) == {} and store.blank((3, 0), b, tokens) == dict.fromkeys(b, tokens)
    assert not store.holds(3) and store.nbytes == 4 * 2 * d * 4
    store.fill((3, 0), b, torch.arange(2), -x)
    store.evict()
    assert not store.holds(2) and torch.equal(store.read((3, 0), b, tokens, "x"), -x)
    store.clear()
    assert store.nbytes == 0 and not store._tables


def test_parts_of_vectors_at_several_layers_come_from_the_whole_ones(fm):
    """Slices and reductions at every layer, of vectors that are kept whole: at
    all of them, at some, and of layers kept apart."""
    from witt.transforms import Transform
    store, d, x = Store(fm.spec), 6, torch.randn(4, 3, 6)
    basis = torch.linalg.qr(torch.randn(6, 2)).Q.T
    parts, projected = _at_layers(4, cols=(1, 4)), tuple(
        ck._replace(transform=Transform.project(basis)) for ck in _at_layers(4))
    store.fill((1, 0), _at_layers(4), torch.arange(3), x.clone())
    pos = Positions.range(0, 3)
    for keys, want in ((parts, x[..., 1:4]), (projected, x @ basis.T)):
        assert store.blank((1, 0), keys, Positions.range(0, 4)) == dict.fromkeys(keys, Positions.range(3, 4))
        assert torch.allclose(store.read((1, 0), keys, pos, "x"), want)
        assert torch.allclose(store.read((1, 0), keys[::2], Positions.list([2, 0]), "x"), want[::2][:, [2, 0]])
        store.fill((1, 0), keys[1:3], torch.tensor([3]), torch.zeros(2, 1, want.shape[2]))        # kept as parts
        assert list(store.blank((1, 0), keys, Positions.range(0, 4))) == [keys[0], keys[3]]
        got = store.read((1, 0), keys[1:3], Positions.range(1, 4), "x")
        assert torch.allclose(got[:, :2], want[1:3, 1:]) and not got[:, 2].any()


def test_part_of_a_vector_is_taken_from_the_whole_when_that_is_kept(fm):
    store, d = OneLayer(Store(fm.spec)), 8
    whole, part = CaptureKey(2, "resid_post", None, None, False), CaptureKey(2, "resid_post", (2, 5), None, False)
    rows = torch.arange(40.0).reshape(5, d)
    store.fill((1, 0), whole, torch.arange(0, 3), rows[:3])
    assert store.blank((1, 0), part, Positions.range(0, 5)) == Positions.range(3, 5)
    assert torch.equal(store.read((1, 0), part, Positions.range(0, 3), "x"), rows[:3, 2:5])
    store.fill((1, 0), part, torch.arange(3, 5), rows[3:, 2:5])          # the rest, as the part it is
    assert store.blank((1, 0), part, Positions.range(0, 5)) is None
    assert torch.equal(store.read((1, 0), part, Positions.list([4, 0, 3, 2]), "x"), rows[[4, 0, 3, 2], 2:5])
    assert store.nbytes == (3 * d + 2 * 3) * 4                           # nothing kept twice


def test_which_positions_a_capture_lacks():
    dense = Capture(torch.tensor([2, 3, 4, 5]), torch.zeros(4, 1))
    assert _lacks(dense, Positions.range(3, 5)) is None
    assert _lacks(dense, Positions.range(0, 8)) == Positions.list([0, 1, 6, 7])
    assert _lacks(dense, Positions.range(4, 8)) == Positions.range(6, 8)
    assert _lacks(dense, Positions.list([5, 9, 2])) == Positions.range(9, 10)
    sparse = Capture(torch.tensor([1, 4, 9]), torch.zeros(3, 1))
    assert _lacks(sparse, Positions.list([9, 1])) is None
    assert _lacks(sparse, Positions.range(1, 5)) == Positions.range(2, 4)
    assert _lacks(sparse, Positions.list([4, 5, 7])) == Positions.list([5, 7])


def test_the_limit_drops_the_least_recently_used_entries(fm):
    d = fm.d_model
    store, label = OneLayer(Store(fm.spec, limit=3 * d * 4)), (1, 0)
    cks = [CaptureKey(l, "resid_post", None, None, False) for l in range(3)]
    for ck in cks:
        store.fill(label, ck, torch.arange(2), torch.zeros(2, d))
    store.read(label, cks[0], Positions.range(0, 2), "x")                # layer 0 was used last
    store.evict()
    assert store.nbytes == 2 * d * 4 and store.blank(label, cks[0], Positions.range(0, 2)) is None
    assert store.blank(label, cks[1], Positions.range(0, 2)) == Positions.range(0, 2)
    store.of.limit = 1
    store.evict()
    assert len(store) == 1                                   # the most recent always stays


# -- what is kept is what a run of its own gives ----------------------------------------------

MODULES = ("resid_post", "resid_pre", "resid_mid", "attn_out", "mlp_out")


def _tokens(rng, n):
    kind = rng.choice(["one", "back", "run", "list", "all"])
    if kind == "one":
        return rng.randrange(n)
    if kind == "back":
        return -rng.randrange(1, n + 1)
    if kind == "run":
        a = rng.randrange(n)
        return slice(a, rng.randrange(a + 1, n + 1))
    if kind == "list":
        return rng.sample(range(n), rng.randrange(1, min(n, 4) + 1))
    return slice(None)


def _layers(rng, n):
    kind = rng.choice(["one", "one", "run", "list"])
    if kind == "one":
        return rng.randrange(n)
    if kind == "run":
        a = rng.randrange(n)
        return slice(a, rng.randrange(a + 1, n + 1))
    return rng.sample(range(n), rng.randrange(1, min(n, 3) + 1))


@pytest.mark.parametrize("seed", range(6))
def test_what_is_kept_equals_a_run_of_its_own(fm, seed):
    """Random edits, clones and reads, in any order: every reference, the old
    ones too, shows what a run of its own would. This is the rectangular
    rule's test: an entry found under an older edit, or kept by another prompt,
    must be the entry."""
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    prompts = [fm.prompt(f"{TEXT} {seed}"), fm.prompt(f"A second prompt of some length, number {seed}")]
    refs, shown = [], []
    with watching(fm) as runs:
        for step in range(60):
            p = rng.choice(prompts)
            n, roll = len(p), rng.random()
            if roll < 0.25:                                  # an edit
                place = getattr(p[_tokens(rng, n)][_layers(rng, fm.n_layers)], rng.choice(MODULES))
                op = rng.choice(["add", "scale", "set", "zero"])
                if op == "add":
                    place += torch.randn(fm.d_model, generator=g)
                elif op == "scale":
                    place *= rng.choice([0.5, -1.0, 2.0])
                elif op == "set":
                    place.copy_(torch.randn(fm.d_model, generator=g))
                else:
                    place.zero_()
            elif roll < 0.32 and len(prompts) < 6:           # a branch
                prompts.append(p.clone())
            elif roll < 0.4 and refs:                        # a reference made earlier, again
                i = rng.randrange(len(refs))
                assert torch.equal(refs[i].cpu(), shown[i])
            else:                                            # a read, of whole vectors or of part of them
                ref = getattr(p[_tokens(rng, n)][_layers(rng, fm.n_layers)], rng.choice(MODULES))
                if rng.random() < 0.3:
                    ref = PARTS[rng.choice(sorted(PARTS))](ref)
                if rng.random() < 0.3:                       # ... in a run that also goes on from there
                    got = witt.compute(ref, p.generate(rng.choice([2, 3]))[:][rng.randrange(fm.n_layers)].mlp_out)[0]
                else:
                    got = ref.cpu()
                assert same(fm, got, fresh(fm, ref)), (seed, step, ref)
                refs.append(ref)
                shown.append(got)
        asked = len(runs)
        for ref, was in zip(refs, shown):                    # every one of them, once more
            assert torch.equal(ref.cpu(), was)
        assert len(runs) == asked                            # all from the store
