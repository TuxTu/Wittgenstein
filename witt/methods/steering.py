"""
Learning interventions: steering vectors fit by gradient descent.

    v = fit_steering(m, prompts, targets, layer=12)            # supervised
    v = reinforce_steering(m, prompts, reward, layer=12)       # latent RL

Supervised: maximize the log-probability of target continuations, teacher
forced, with the vector added at one layer. Each step is one differentiable
batched forward on the torch backend.

Latent RL (REINFORCE): sample continuations on the engine with the current
vector (rollout), score them, then replay the samples differentiably and step
along reward-weighted log-probability gradients. Rollout and replay are one lazy
graph (``Generation.logprob``); the engine never needs gradients. Both loops are
ordinary PyTorch training loops: a lazy loss, ``backward()``, ``opt.step()``.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import torch

from ..frontend.model import Model
from ..frontend.roots import GEN


def fit_steering(m: Model, prompts: Sequence[str], targets: Sequence[str], layer: int, *,
                 module: str = "resid_post", steps: int = 50, lr: float = 1e-2,
                 init: Optional[torch.Tensor] = None, on: str = "all",
                 callback: Optional[Callable[[int, float], None]] = None) -> torch.Tensor:
    """A vector added at ``layer`` that makes ``targets`` likely after ``prompts``.
    ``on``: "all" positions, or "target" positions only."""
    v = (torch.zeros(m.spec.feature_dim(module)) if init is None else init.clone().float())
    v.requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    pairs = [(m.tokenizer(p)["input_ids"],                         # with BOS, as m.prompt
              m.tokenizer(t, add_special_tokens=False)["input_ids"]) for p, t in zip(prompts, targets)]
    for step in range(steps):
        terms = []
        for ids, tgt in pairs:
            x = m.prompt(ids + tgt)
            P = len(ids)
            where = slice(None) if on == "all" else slice(P, len(x))
            x[where][layer][module] += v
            terms.append(x.logprob()[P - 1:].sum())      # the target tokens, teacher-forced
        loss = -torch.stack(terms).mean()                # lazy: one batched differentiable forward
        opt.zero_grad()
        loss.backward()
        opt.step()
        if callback is not None:
            callback(step, float(loss))
    return v.detach()


def reinforce_steering(m: Model, prompts: Sequence[str], reward: Callable[[List[str]], torch.Tensor],
                       layer: int, *, module: str = "resid_post", steps: int = 20,
                       samples: int = 4, max_new_tokens: int = 16, temperature: float = 1.0,
                       lr: float = 1e-2, init: Optional[torch.Tensor] = None,
                       callback: Optional[Callable[[int, float], None]] = None) -> torch.Tensor:
    """Steer generated positions to maximize ``reward(texts) -> (n,)``, by REINFORCE
    with a mean baseline. Rollouts run on the engine; replays carry gradients."""
    v = (torch.zeros(m.spec.feature_dim(module)) if init is None else init.clone().float())
    v.requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    for step in range(steps):
        group = m.prompts([p for p in prompts for _ in range(samples)])
        group[:][GEN][layer][module] += v
        gens = group.generate(max_new_tokens, temperature=temperature)
        r = torch.as_tensor(reward(gens.texts), dtype=torch.float32)
        advantage = (r - r.mean()).to(torch.float32)
        logp = gens.logprob().sum(-1)                       # (n,): the replay, on the autograd graph
        loss = -(advantage * logp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if callback is not None:
            callback(step, float(r.mean()))
    return v.detach()
