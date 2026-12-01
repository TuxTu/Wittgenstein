"""A11 extension (tutorial/11-engines.md, part 2): min-p sampling on the serving
engines. Builds on A08's: the guard in each engine's ``_sampling`` that refused
min_p > 0 goes, and the engine's own sampler gets it (SGLang's sampling-parameter
dict, vLLM's SamplingParams). Where an engine's sampler would not sample as
``witt.ir.Sampling`` defines min-p, the client still refuses, with a BackendError
that says why: on SGLang, min_p with top_p < 1 (vLLM samples it), and min_p in
SGLang's deterministic mode. Runs on a GPU, on the engine WITT_SERVING names.
"""
import pytest
import torch

import witt
from conftest import HAS_CUDA, SERVING, serving_args
from witt.backends.base import BackendError

pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="needs a usable CUDA GPU")
pytest.importorskip(SERVING)


@pytest.fixture(scope="module")
def em(model_name):
    m = witt.load(model_name, engine=SERVING, engine_args=serving_args(0.4))
    yield m
    m.engine.close()


def test_min_p_one_is_greedy_on_the_engine(em):
    p = em.prompt("The Eiffel Tower is in the city of")
    assert p.generate(8, temperature=1.0, min_p=1.0).token_ids == p.generate(8).token_ids


def test_sampled_tokens_pass_the_cut_on_the_engine(em):
    p = em.prompt("The Eiffel Tower is in the city of")
    m, t = 0.3, 1.2
    gens = [p.generate(8, temperature=t, min_p=m) for _ in range(4)]
    for gen in gens:
        toks = gen.token_ids
        first, rest = witt.compute(p[-1].logits, gen[:].logits)
        for z, tok in zip([first, *rest], toks):
            probs = torch.softmax(z.float() / t, -1)
            assert probs[tok] >= 0.9 * m * probs.max(), (tok, float(probs[tok]), float(probs.max()))


def test_min_p_restricts_what_plain_sampling_would_pick(em):
    p = em.prompt("Once upon a time")
    free = {tuple(p.generate(4, temperature=2.0).token_ids) for _ in range(6)}
    cut = {tuple(p.generate(4, temperature=2.0, min_p=1.0).token_ids) for _ in range(6)}
    assert len(cut) == 1 and len(free) > 1


def test_min_p_with_top_p_is_refused_on_sglang_and_sampled_on_vllm(em):
    """Sampling cuts to min-p before top-p (the nucleus is taken over what min-p
    left), as the torch backend and vLLM do. SGLang cuts after top-p: with
    top_p < 1 the two orders keep different tokens, so SGLang refuses the pair."""
    p = em.prompt("The Eiffel Tower is in the city of")
    m, top_p, t = 0.1, 0.8, 1.2
    gen = p.generate(8, temperature=t, min_p=m, top_p=top_p)
    if SERVING == "sglang":
        with pytest.raises(BackendError, match="top_p"):
            gen.token_ids
        return
    toks = gen.token_ids
    assert len(toks) == 8
    first, rest = witt.compute(p[-1].logits, gen[:].logits)
    for z, tok in zip([first, *rest], toks):
        probs = torch.softmax(z.float() / t, -1)
        assert probs[tok] >= 0.9 * m * probs.max(), (tok, float(probs[tok]), float(probs.max()))


def test_min_p_is_refused_in_sglangs_deterministic_mode(em, monkeypatch):
    """SGLang's deterministic mode (which seeded samples need) seeds every
    request, and its sampler asserts that no seed comes with min-p, in the
    scheduler, which then stops the client's process. The client refuses before
    anything reaches the engine, so this engine, marked deterministic, shows it."""
    if SERVING != "sglang":
        pytest.skip("SGLang's deterministic mode")
    monkeypatch.setattr(em.engine, "deterministic", True)
    p = em.prompt("The Eiffel Tower is in the city of")
    with pytest.raises(BackendError, match="deterministic"):
        p.generate(4, temperature=1.0, min_p=0.3).token_ids
