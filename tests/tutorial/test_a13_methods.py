"""A13 (tutorial/13-capstone.md), rebuild check: activation patching is one plan."""
import torch

import witt
from witt.methods.patching import activation_patching


def _pair(fm):
    c, k = fm.prompt("The capital of France is"), fm.prompt("The capital of Italy is")
    assert len(c) == len(k)
    return c, k


def _metric(fm):
    a, b = (fm.tokenizer.encode(w, add_special_tokens=False)[0] for w in (" Paris", " Rome"))
    return lambda p: p[-1].logits[a] - p[-1].logits[b]


def test_activation_patching_is_one_batched_compute(fm, monkeypatch):
    calls = []
    evaluate = fm._evaluate
    monkeypatch.setattr(fm, "_evaluate", lambda *a, **kw: calls.append(1) or evaluate(*a, **kw))
    c, k = _pair(fm)
    metric = _metric(fm)
    res = activation_patching(fm, c, k, metric, layers=[0, 2], tokens=[1, len(k) - 1])
    assert len(calls) == 1
    assert res.effects.shape == (2, 2) and res.layers == [0, 2] and res.tokens == [1, len(k) - 1]
    clean, corrupt = witt.compute(metric(c), metric(k))
    assert abs(res.clean - float(clean)) < 1e-4 and abs(res.corrupt - float(corrupt)) < 1e-4
    v = fm.prompt(k.token_ids)
    v[1][2].resid_post = c[1][2].resid_post
    assert abs(float(witt.compute(metric(v))) - float(res.patched[0, 1])) < 1e-4
    assert torch.allclose(res.normalized, (res.patched - res.corrupt) / (res.clean - res.corrupt))
    assert torch.allclose(res.effects, res.patched - res.corrupt)
