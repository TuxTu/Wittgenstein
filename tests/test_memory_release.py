"""Rollout engine and gradient backend sharing one GPU (SGLang's memory saver,
vLLM's sleep mode)."""
import os

import pytest
import torch

from conftest import HAS_CUDA, at, serving_args

ENGINE = os.environ.get("WITT_ENGINE")
pytestmark = pytest.mark.skipif(not HAS_CUDA or ENGINE not in ("sglang", "vllm"),
                                reason="needs a serving engine on a GPU")


def test_engine_releases_its_kv_cache_while_gradients_run(model_name):
    import witt
    m = witt.load(model_name, engine=ENGINE, grad_dtype=torch.float32,
                  release_during_grad=("kv_cache",),
                  engine_args=serving_args(0.5, engine=ENGINE))
    try:
        d, l = m.spec.hidden_size, at(m.spec, 0.4)
        w = torch.zeros(d, requires_grad=True)
        p = m.prompt("Once upon a time")
        p[witt.GEN][l].resid_post += w
        gen = p.generate(4, temperature=1.0)
        loss = -gen.logprob().sum()                      # replay with the KV cache released
        loss.backward()
        assert w.grad is not None and torch.isfinite(w.grad).all()
        after = m.prompt("The engine serves again after resuming")
        assert len(after.generate(3).token_ids) == 3       # the KV cache came back
    finally:
        m.engine.close()
