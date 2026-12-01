"""A08 extension (tutorial/08-torch-backend.md, part 2): min-p sampling.

``p.generate(n, temperature=t, min_p=m)`` (and a group's) samples, at each step,
only among tokens whose probability (at temperature t, after any top-k cut) is
at least ``m`` times the most likely token's; then top-p applies to what is
left, renormalized. ``min_p=0`` (the default) changes nothing, ``min_p=1``
keeps only the most likely tokens.

Sampling is one value, ``witt.ir.Sampling``: min_p is one more of its fields,
0 <= min_p <= 1, checked when the value is made (so where ``generate`` is
written). ``ir.Run``, the compiler's ``State`` and ``BackendRequest`` carry the
value unchanged; each backend reads it where it samples: the torch backend's
``sample``, and each serving engine's ``_sampling``, which translates it for
the engine. The engines get min_p in A11; until then they must refuse it, with
a ``BackendError`` that says what to do instead, rather than ignore it.
"""
import pytest
import torch

import witt
from witt.backends.base import BackendError, BackendRequest
from witt.backends.torch import sample
from witt.ir import Sampling
from witt.wire import WireProgram


def _req(**sampling):
    return BackendRequest([1], WireProgram(), 1, sampling=Sampling(**sampling))


def test_min_p_keeps_tokens_near_the_top():
    g = torch.Generator().manual_seed(0)
    logits = torch.log(torch.tensor([[0.40, 0.25, 0.20, 0.15], [0.40, 0.25, 0.20, 0.15]]))
    reqs = [_req(temperature=1.0, min_p=0.55), _req(temperature=1.0)]
    draws = torch.stack([sample(logits, reqs, g) for _ in range(3000)])
    assert set(draws[:, 0].tolist()) == {0, 1}                       # 0.25 >= 0.55 * 0.40 > 0.20
    assert set(draws[:, 1].tolist()) == {0, 1, 2, 3}                 # the default: untouched
    share = (draws[:, 0] == 0).float().mean()
    assert abs(share - 0.40 / 0.65) < 0.03                           # renormalized over what is left
    assert sample(logits, [_req(temperature=1.0, min_p=1.0)] * 2, g).tolist() == [0, 0]


def test_top_p_is_taken_over_what_min_p_left():
    g = torch.Generator().manual_seed(0)
    logits = torch.log(torch.tensor([[0.40, 0.25, 0.20, 0.15]]))
    # min_p keeps {0, 1}, renormalized to (0.615, 0.385): a nucleus of 0.6 is token 0
    # alone. Taken over the whole distribution (0.40 < 0.6), it would keep both.
    reqs = [_req(temperature=1.0, min_p=0.55, top_p=0.6)]
    assert {sample(logits, reqs, g).item() for _ in range(300)} == {0}


def test_min_p_reaches_the_backend(fm, monkeypatch):
    seen = []
    execute = fm.executor.forward.execute

    def spy(requests, **kw):
        seen.extend(requests)
        return execute(requests, **kw)
    monkeypatch.setattr(fm.executor.forward, "execute", spy)
    p = fm.prompt("The Eiffel Tower is in the city of")
    g = p.generate(3, temperature=1.0, min_p=0.3)
    assert g.run.sampling.min_p == 0.3
    g.token_ids
    assert [r.sampling.min_p for r in seen] == [0.3]
    assert BackendRequest([1], WireProgram()).sampling.min_p == 0.0


def test_every_sampled_token_passes_the_cut(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    m = 0.2
    gen = p.generate(6, temperature=1.5, min_p=m)
    toks = gen.token_ids
    first, rest = witt.compute(p[-1].logits, gen[:].logits)          # what each step sampled from
    for z, t in zip([first, *rest], toks):
        probs = torch.softmax(z.float() / 1.5, -1)
        assert probs[t] >= m * probs.max() - 1e-6


def test_min_p_one_is_greedy(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    assert p.generate(5, temperature=1.0, min_p=1.0).token_ids == p.generate(5).token_ids


def test_groups_and_bad_values(fm):
    g = fm.prompts(["The Eiffel Tower is in", "The Colosseum is in"]).generate(3, temperature=1.0, min_p=0.5)
    assert all(x.run.sampling.min_p == 0.5 for x in g)
    p = fm.prompt("The Eiffel Tower is in")
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="min_p"):
            p.generate(3, temperature=1.0, min_p=bad)
        with pytest.raises(ValueError, match="min_p"):
            witt.ir.Sampling(1.0, min_p=bad)


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_the_serving_engines_never_ignore_min_p(engine):
    """A08 refuses min_p on each serving engine, naming the engine that samples
    with it; A11 passes it on. Either way the engine never samples without it."""
    translate = pytest.importorskip(f"witt.backends.{engine}")._sampling
    try:
        params = translate(Sampling(1.0, min_p=0.3))
    except BackendError as e:
        assert "torch" in str(e), f"say what to do instead: {e}"
    else:
        assert params["min_p"] == 0.3
