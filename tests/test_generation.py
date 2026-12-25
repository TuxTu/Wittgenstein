"""Generations that end (``stop``), prompts that take a step (``p.step()``), and
watching a generation whose end is not known yet. The tiny models are random and
end nothing of their own accord: the tests stop at a token they do generate."""
import pytest
import torch

import witt
from conftest import fp32_close, made_to_say

TEXT = "The capital of Australia is a city that"
HOW = dict(temperature=1.0, seed=3)          # greedy, a random model may repeat one token


@pytest.fixture(scope="module")
def whole(fm):
    """A generation that does not stop, and how long the same one is that ends
    at a token in the middle of it."""
    g = fm.prompt(TEXT).generate(20, **HOW)
    ids = g.token_ids
    return g, next(i for i in range(5, 15) if ids[i] not in ids[:i]) + 1


def same(a, b):
    return fp32_close(a.cpu(), b.cpu())


def test_a_generation_ends_at_the_token_asked_for(fm, whole):
    full, n = whole
    end = full.token_ids[n - 1]
    g = fm.prompt(TEXT).generate(20, stop=end, **HOW)
    assert g._count is None                                  # how many is not known yet
    assert f"{n} tokens: {g.text!r}" in repr(g)              # shown, it has run
    assert g.token_ids == full.token_ids[:n] and g.text == fm.tokenizer.decode(g.token_ids)
    assert len(g) == n - 1                                   # the last is not fed back
    h = g[:][1].resid_post
    assert h.shape == (n - 1, fm.d_model) and same(h, full[:n - 1][1].resid_post)
    assert same(g[-1][2].resid_post, full[n - 2][2].resid_post)
    assert g.logprob().shape == (n,) and same(g.logprob(), full.logprob()[:n])
    with pytest.raises(IndexError):
        g[n - 1]


def test_naming_a_position_or_the_length_runs_it(fm, whole):
    full, n = whole
    end = full.token_ids[n - 1]
    assert len(fm.prompt(TEXT).generate(20, stop=end, **HOW)) == n - 1
    g = fm.prompt(TEXT).generate(20, stop=end, **HOW)
    assert g[-1][1].resid_post.shape == (fm.d_model,) and g._count == n
    g = fm.prompt(TEXT).generate(20, stop=end, **HOW)
    h = witt.compute(g.prompt[-1][1].resid_post, g[:][1].resid_post)[1]
    assert h.shape == (n - 1, fm.d_model)


def test_what_stop_takes(fm, whole):
    full, n = whole
    p, eos = fm.prompt(TEXT), fm.eos_ids
    ids = full.token_ids
    assert p.generate(4).run.stop == p.generate(4, stop=False).run.stop == ()
    assert set(p.generate(4, stop=True).run.stop) == eos
    assert set(p.generate(4, stop="</think>").run.stop) == eos | {fm.token("</think>")}
    assert set(p.generate(4, stop=["</think>", 7]).run.stop) == eos | {fm.token("</think>"), 7}
    first = min(ids.index(ids[n - 1]), ids.index(ids[2]))
    assert p.generate(20, stop=[ids[n - 1], ids[2]], **HOW).token_ids == ids[:first + 1]
    never = next(t for t in range(100, 200) if t not in ids)
    assert p.generate(20, stop=never, **HOW).token_ids == ids               # the limit
    assert p.generate(1, stop=ids[0], **HOW).token_ids == ids[:1]
    with pytest.raises(ValueError, match="2 tokens, not one"):
        p.generate(4, stop="two words")
    with pytest.raises(ValueError, match="fixed number of tokens"):
        p.generate(8, stop=True, latent=2)


def test_the_text_ends_where_the_generation_does(fm):
    p = fm.prompt(TEXT)
    ids = made_to_say(fm, p, "is not Sydney.")
    g = p.generate(30, stop=True)
    assert g.token_ids == ids and g.text == "is not Sydney."
    assert p.generate(30).text == g.text                     # one that runs on says no more


def test_the_members_of_a_group_end_on_their_own(fm, whole):
    full, n = whole
    end = full.token_ids[n - 1]
    ps = fm.prompts([TEXT, "One two three four", "A"])
    want = []
    for q in ps:
        ids = q.generate(20, **HOW).token_ids
        cut = next((i for i, t in enumerate(ids) if t == end or t in fm.eos_ids), len(ids) - 1)
        want.append(ids[:cut + 1])
    gg = ps.generate(20, stop=end, **HOW)
    assert gg.token_ids == want
    assert len(fm.last.executed) == 3                        # in one batch
    assert gg.texts == [g.text for g in gg.generations]
    for g, ids, q in zip(gg.generations, want, ps):
        assert same(g[:][1].resid_post, q.generate(len(ids), **HOW)[:][1].resid_post)


def test_an_ended_generation_replays_with_gradients(fm, whole):
    full, n = whole
    v = torch.zeros(fm.d_model, requires_grad=True)
    p = fm.prompt(TEXT)
    p[witt.GEN][1].resid_post += v
    ended, fixed = p.generate(20, stop=full.token_ids[n - 1], **HOW), p.generate(n, **HOW)
    a, = torch.autograd.grad(ended.logprob().sum(), v)
    b, = torch.autograd.grad(fixed.logprob().sum(), v)
    assert float(a.abs().max()) > 0 and fp32_close(a, b)


# -- a token at a time ---------------------------------------------------------------------

def test_steps_are_a_generation(fm):
    p, v = fm.prompt(TEXT), torch.randn(fm.d_model, generator=torch.Generator().manual_seed(0)) * 3
    p[witt.GEN][1].resid_post += v
    p[-1][0].resid_post += v                                 # the last token: not of those that follow
    p[len(p) + 2][1].resid_post *= 0.5                       # the third token generated
    want = p.generate(6).token_ids
    q = p
    for k in range(6):
        q = q.step()
        assert q.token_ids == p.token_ids + want[:k + 1] and len(q.edits) == 3
    assert p.step(6).token_ids == q.token_ids
    fresh = fm.prompt(q.token_ids)
    fresh[len(p):][1].resid_post += v
    fresh[len(p) - 1][0].resid_post += v
    fresh[len(p) + 2][1].resid_post *= 0.5
    assert same(q[:][:].resid_post, fresh[:][:].resid_post)
    assert p.step(**HOW).token_ids == p.token_ids + p.generate(1, **HOW).token_ids


def test_a_step_keeps_what_is_computed(fm):
    p = fm.prompt(TEXT)
    p[2][1].resid_post *= 2.0
    h = p[:][:].resid_post.cpu()
    q = p.step()
    assert type(q) is witt.Prompt and len(q) == len(p) + 1 and len(p) == len(h)
    assert torch.equal(q[:len(p)][:].resid_post.cpu(), h)
    assert not fm.last.executed or fm.spec.rope_by_length    # nothing ran for it
    q[3][1].resid_post *= 0.0                                # an edit of the new one is its own
    assert torch.equal(p[:][:].resid_post.cpu(), h)


# -- watching one ------------------------------------------------------------------------------

def test_watching_a_generation_that_may_end(fm, whole):
    full, n = whole
    end, u = full.token_ids[n - 1], torch.randn(fm.d_model, generator=torch.Generator().manual_seed(1))
    g = fm.prompt(TEXT).generate(20, stop=end, **HOW)
    mon = witt.monitor(g, score=lambda g: g[:][1].resid_post @ u, late=lambda g: g[2:][0].resid_post)
    seen = []
    mon.run(lambda ev: seen.append((ev.token, float(ev["score"]), "late" in ev.values)))
    assert [t for t, *_ in seen] == full.token_ids[:n - 1]   # none after its end
    assert [late for *_, late in seen] == [False, False] + [True] * (n - 3)
    want = full[:n - 1][1].resid_post @ u
    assert same(torch.tensor([s for _, s, _ in seen]), want) and same(mon.values["score"], want)
    assert mon.values["late"].shape == (n - 3, fm.d_model)
    assert same(g[:][1].resid_post, full[:n - 1][1].resid_post)      # what is read later agrees


def test_watching_the_tokens_alone(fm, whole):
    full, n = whole
    for stop, count in ((None, 19), (full.token_ids[n - 1], n - 1)):
        g = fm.prompt(TEXT).generate(20, stop=stop, **HOW)
        mon = witt.monitor(g)
        assert [ev.token for ev in mon] == full.token_ids[:count] and mon.values == {}


@pytest.mark.parametrize("ends", [True, False])
def test_a_group_is_watched_member_by_member(fm, whole, ends):
    full, n = whole
    ps = fm.prompts([TEXT, "One two three four", "A"])
    gg = ps.generate(20, stop=full.token_ids[n - 1] if ends else None, **HOW)
    mon = witt.monitor(gg, size=lambda g: g[:][1].resid_post.norm(dim=-1),
                       top=lambda g: g[:][-1].logits.topk(2))
    seen = {0: [], 1: [], 2: []}
    mon.run(lambda ev: seen[ev.member].append((ev.token, ev["size"], ev["top"])))
    assert len(mon.values["size"]) == len(mon.values["top"]) == 3
    for i, g in enumerate(gg.generations):
        assert [t for t, *_ in seen[i]] == g.token_ids[:-1]
        size, top = g[:][1].resid_post.norm(dim=-1), g[:][-1].logits.topk(2)
        assert same(mon.values["size"][i], size) and same(torch.stack([s for _, s, _ in seen[i]]), size)
        assert same(mon.values["top"][i][0], top[0]) and torch.equal(mon.values["top"][i][1], top[1].cpu())


def test_a_value_past_the_end_is_empty(fm, whole):
    full, n = whole
    g = fm.prompt(TEXT).generate(20, stop=full.token_ids[n - 1], **HOW)
    mon = witt.monitor(g, x=lambda g: g[n + 1:][1].resid_post)
    assert mon.run() == [] or all("x" not in ev.values for ev in mon.events)
    assert mon.values["x"].shape == (0, fm.d_model)


def test_what_a_live_value_may_name(fm, whole):
    full, n = whole
    g = fm.prompt(TEXT).generate(20, stop=full.token_ids[n - 1], **HOW)
    with pytest.raises(ValueError, match="to its end"):
        witt.monitor(g, x=lambda g: g[3][1].resid_post)
    A = next(l for l in range(fm.n_layers) if fm.spec.missing(l, "attn_pattern") is None)
    with pytest.raises(ValueError, match="how many keys"):
        witt.monitor(g, x=lambda g: g[:][A].attn_pattern)
    witt.monitor(g).run()                                    # afterwards it is known
    assert g[:][A].attn_pattern.shape == (n - 1, fm.spec.n_heads, len(g.prompt) + n - 1)
    assert same(g[:][A].attn_pattern, fm.prompt(TEXT).generate(n, **HOW)[:][A].attn_pattern)
