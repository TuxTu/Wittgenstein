"""
Contrastive directions: difference-in-means vectors, and the three things done
with them (ablate, add, read).

    d = mean_difference(m, harmful, harmless)                   # every layer, last token
    ablate_direction(p, d.unit(l))          # out of every residual-stream state, every position
    p[witt.ALL][l].resid_post += d[l]       # activation addition, where it was measured
    p[-1][l].resid_post @ d.unit(l)         # monitoring: a projection, on the device

One recipe behind several results: the refusal direction (Arditi et al. 2024),
contrastive activation addition (Rimsky et al. 2024), persona vectors (Chen et
al. 2025; responses averaged over their tokens), linear probes' mean-difference
baseline. ``where`` picks the tokens averaged in each item: an index (-1: the
last prompt token), a slice, a Span (a chat message), or a function of the item.
Items may be prompts or generations: a generation's tokens are its computed
generated positions, so ``where=slice(None)`` averages a response.

Means are accumulated on the client in fp32, one plan per ``batch`` items, so
memory is one batch of reads whatever the dataset size.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Union

import torch

from ..frontend.group import PromptGroup
from ..frontend.model import Model, compute
from ..frontend.roots import ALL, Prompt
from ..frontend.ref import ActivationRef

Where = Union[int, slice, object, Callable]

#: The residual-stream states a direction is ablated from: the input to the
#: first layer, and after each layer's attention and MLP blocks.
STREAM = ("resid_mid", "resid_post")


def _items(m: Model, items: Iterable) -> List:
    return [x if not isinstance(x, (str, list, tuple)) else m.prompt(x) for x in items]


def _layers(m: Model, layers: Optional[Sequence[int]]) -> List[int]:
    return list(range(m.spec.n_layers)) if layers is None else [int(l) for l in layers]


def mean_activations(m: Model, items: Iterable, *, where: Where = -1,
                     layers: Optional[Sequence[int]] = None, module: str = "resid_post",
                     batch: int = 32) -> torch.Tensor:
    """(len(layers), d): the mean over items of each item's mean over its
    ``where`` tokens, fp32 on the CPU."""
    items, layers = _items(m, items), _layers(m, layers)
    if not items:
        raise ValueError("no items to average")
    total = torch.zeros(len(layers), m.spec.feature_dim(module), dtype=torch.float64)
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        refs = [x[where(x) if callable(where) else where][layers][module] for x in chunk]
        values = compute(*refs)
        for v in (values if isinstance(values, list) else [values]):
            v = v.double().cpu()
            total += v.mean(0) if v.dim() == 3 else v      # (T, L, d) -> (L, d)
    return (total / len(items)).float()


@dataclass
class Directions:
    """One difference-in-means vector per layer: ``positive`` minus ``negative``."""

    vectors: torch.Tensor           # (len(layers), d), fp32
    positive: torch.Tensor          # the two means it is the difference of
    negative: torch.Tensor
    layers: List[int]
    module: str

    def __getitem__(self, layer: int) -> torch.Tensor:
        return self.vectors[self.layers.index(layer)]

    def unit(self, layer: int) -> torch.Tensor:
        v = self[layer]
        return v / v.norm().clamp_min(1e-12)

    @property
    def norms(self) -> torch.Tensor:
        return self.vectors.norm(dim=-1)

    def __repr__(self) -> str:
        span = (f"layers {self.layers[0]}..{self.layers[-1]}" if len(self.layers) > 1
                else f"layer {self.layers[0]}")
        return f"Directions({span}, d={self.vectors.shape[-1]}, {self.module})"


def mean_difference(m: Model, positive: Iterable, negative: Iterable, *, where: Where = -1,
                    layers: Optional[Sequence[int]] = None, module: str = "resid_post",
                    batch: int = 32) -> Directions:
    """mean(positive) − mean(negative) at every layer: each item's mean over its
    ``where`` tokens (default the last token, as for a steering vector from
    contrast prompts; ``slice(None)`` averages every token), then the mean over
    items. ``positive``/``negative``: texts, token ids, prompts or generations."""
    layers = _layers(m, layers)
    kw = dict(where=where, layers=layers, module=module, batch=batch)
    pos = mean_activations(m, positive, **kw)
    neg = mean_activations(m, negative, **kw)
    return Directions(pos - neg, pos, neg, layers, module)


def ablate_direction(target: Union[Prompt, PromptGroup], direction: torch.Tensor, *,
           layers: Optional[Sequence[int]] = None, where=ALL):
    """Directional ablation: project ``direction`` out of every residual-stream
    state (the embedding and, at each layer, after attention and after the MLP)
    at every ``where`` position, generated ones included. Equivalent to
    orthogonalizing every weight that writes to the stream (Arditi et al. 2024,
    §4.1). Returns ``target``."""
    r = direction.float().reshape(1, -1)
    r = r / r.norm().clamp_min(1e-12)
    members = target.prompts if isinstance(target, PromptGroup) else [target]
    for p in members:
        spec = p._model.spec
        chosen = _layers(p._model, layers)
        p[where][0].embed.project_out_(r)
        for module in STREAM:
            have = [l for l in chosen if spec.missing(l, module) is None]
            if have:
                p[where][have][module].project_out_(r)
    return target


def refusal_score(logits: ActivationRef, refusal_ids: Sequence[int]) -> ActivationRef:
    """Log-odds that the next token is one of ``refusal_ids`` (Arditi et al.
    2024): log p − log(1 − p), p = Σ softmax(logits)[refusal_ids]. Lazy; the
    chosen tokens' log-probabilities leave the device, never a vocabulary row."""
    s = torch.logsumexp(logits.log_softmax(-1)[..., list(refusal_ids)], dim=-1)
    return s - torch.log1p(-torch.exp(s).clamp_max(1 - 1e-6))


@dataclass
class Selection:
    layer: int
    scores: torch.Tensor            # (layers, 3): bypass, induce, KL
    layers: List[int]


def select_direction(m: Model, directions: Directions, harmful: Sequence, harmless: Sequence,
                     refusal_ids: Sequence[int], *, max_layer_frac: float = 0.8,
                     max_kl: float = 0.1, min_induce: Optional[float] = 0.0) -> Selection:
    """Arditi et al.'s choice among per-layer candidates. For each layer l:

    - bypass: mean refusal score on ``harmful`` with r̂_l ablated (lower is better);
    - induce: mean refusal score on ``harmless`` with r_l added where it was
      measured (resid_post[l] by default: Arditi et al. add at the next
      layer's input, the same state);
    - KL:     mean KL(clean ‖ ablated) of the next-token distribution on ``harmless``.

    The chosen layer minimizes bypass among those with l < max_layer_frac·L,
    KL < max_kl and induce > min_induce (None: no induce filter). Each
    candidate's three metrics run as one plan.
    """
    harmful, harmless = _items(m, harmful), _items(m, harmless)
    L = m.spec.n_layers

    def variant(x: Prompt) -> Prompt:
        return x.clone()                          # its tokens and edits, a branch to edit

    rows = []
    clean = [x[-1].logits for x in harmless]
    base = torch.stack([v.float().cpu() for v in _as_list(compute(*clean))]).log_softmax(-1)
    for l in directions.layers:
        r_hat, r = directions.unit(l), directions[l]
        bypass = [refusal_score(ablate_direction(variant(x), r_hat)[-1].logits, refusal_ids) for x in harmful]
        induce = []
        for x in harmless:
            v = variant(x)
            v[ALL][l][directions.module] += r            # where it was measured
            induce.append(refusal_score(v[-1].logits, refusal_ids))
        ablated = [ablate_direction(variant(x), r_hat)[-1].logits for x in harmless]
        out = _as_list(compute(*bypass, *induce, *ablated))
        nb, ni = len(bypass), len(induce)
        b = torch.stack([o.float().cpu().reshape(()) for o in out[:nb]]).mean()
        i = torch.stack([o.float().cpu().reshape(()) for o in out[nb:nb + ni]]).mean()
        q = torch.stack([o.float().cpu() for o in out[nb + ni:]]).log_softmax(-1)
        kl = (base.exp() * (base - q)).sum(-1).mean()
        rows.append((float(b), float(i), float(kl)))
    scores = torch.tensor(rows)
    ok = [j for j, l in enumerate(directions.layers)
          if l < max_layer_frac * L and scores[j, 2] < max_kl
          and (min_induce is None or scores[j, 1] > min_induce)]
    if not ok:
        raise ValueError(f"no layer passes the filters (layer < {max_layer_frac}·L, KL < {max_kl}, "
                         f"induce > {min_induce}); scores (bypass, induce, KL) per layer:\n{scores}")
    best = min(ok, key=lambda j: float(scores[j, 0]))
    return Selection(directions.layers[best], scores, list(directions.layers))


def _as_list(v):
    return v if isinstance(v, list) else [v]
