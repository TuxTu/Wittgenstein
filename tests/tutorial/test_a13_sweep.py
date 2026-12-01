"""A13 extension (tutorial/13-capstone.md, part 2): a steering sweep in one plan.

    sweep = witt.methods.steering.steering_sweep(m, prompt, vector, metric,
                                                 layers=[...], coefs=[...],
                                                 module="resid_post", tokens=None)

``prompt``: text, token ids or a Prompt (as it is, patches included). For
every (layer, coef), a branch of it (``Prompt.clone``) gets ``coef * vector``
added at ``[tokens][layer][module]`` (``tokens``: a token selector, default
every prompt position), and ``metric(variant)`` (a scalar lazy value) is
measured; ``baseline`` is the metric of the prompt itself, unsteered. Every
value is computed in one ``witt.compute``: one plan, batched backend calls.

Returns ``Sweep``, named like ``witt.methods.patching``'s results:
``steered`` (len(layers), len(coefs)) float tensor of the metric per variant,
``baseline`` (float), ``layers``, ``coefs`` (lists), ``effects`` (steered −
baseline) and ``best()`` → the (layer, coef) with the largest steered metric.
"""
import pytest
import torch

import witt
from witt.methods.steering import steering_sweep


def _metric(fm):
    a, b = (fm.tokenizer.encode(w, add_special_tokens=False)[0] for w in (" Paris", " Rome"))
    return lambda p: p[-1].logits[a] - p[-1].logits[b]


@pytest.fixture
def counted(fm, monkeypatch):
    calls = []
    evaluate = fm._evaluate
    monkeypatch.setattr(fm, "_evaluate", lambda *a, **kw: calls.append(1) or evaluate(*a, **kw))
    return calls


def test_a_sweep_is_one_compute_and_matches_each_variant(fm, counted):
    text = "The Eiffel Tower is in the city of"
    v = torch.randn(fm.spec.hidden_size, generator=torch.Generator().manual_seed(0))
    metric = _metric(fm)
    sweep = steering_sweep(fm, text, v, metric, layers=[1, 3], coefs=[-2.0, 0.0, 4.0])
    assert len(counted) == 1
    assert sweep.steered.shape == (2, 3) and sweep.layers == [1, 3] and sweep.coefs == [-2.0, 0.0, 4.0]
    assert abs(sweep.steered[0, 1] - sweep.baseline) < 1e-4            # coef 0 is the baseline
    for i, layer in enumerate([1, 3]):
        for j, c in enumerate([-2.0, 4.0]):
            q = fm.prompt(text)
            q[:][layer].resid_post += c * v
            assert abs(float(witt.compute(metric(q))) - float(sweep.steered[i, 2 * j])) < 1e-4
    assert torch.allclose(sweep.effects, sweep.steered - sweep.baseline)
    i = int(sweep.steered.argmax())
    assert sweep.best() == (sweep.layers[i // 3], sweep.coefs[i % 3])


def test_tokens_module_and_prompt_kinds(fm, counted):
    p = fm.prompt("The Eiffel Tower is in the city of")
    p[1][1].resid_post += 100.0                                          # carried over: a clone
    v = torch.randn(fm.spec.hidden_size, generator=torch.Generator().manual_seed(1))
    metric = _metric(fm)
    last = steering_sweep(fm, p, v, metric, layers=[2], coefs=[3.0], tokens=[-1], module="mlp_out")
    every = steering_sweep(fm, p.token_ids, v, metric, layers=[2], coefs=[3.0], module="mlp_out")
    q = p.clone()
    q[-1][2].mlp_out += 3.0 * v
    want = float(witt.compute(metric(q)))
    assert abs(float(last.steered[0, 0]) - want) < 1e-4
    assert abs(last.baseline - float(witt.compute(metric(p)))) < 1e-4
    assert p.version == 1                                                # the prompt itself: untouched
    assert abs(float(every.steered[0, 0]) - want) > 1e-6
    assert len(counted) == 2 + 2                                         # two sweeps, two checks


def test_a_vector_of_the_wrong_width_is_refused(fm):
    with pytest.raises(ValueError):
        steering_sweep(fm, "The Eiffel Tower is in", torch.ones(3), _metric(fm), layers=[1], coefs=[1.0])
