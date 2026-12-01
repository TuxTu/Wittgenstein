"""
Circuit discovery: activation patching and attribution patching.

    res = activation_patching(m, clean, corrupt, metric, module="resid_post")
    res.patched            # (tokens, layers): the corrupt run's metric with that one site
                           #   patched to its clean value
    res.effects            # patched − corrupt: how far patching the site moves the metric
    res.normalized         # the fraction recovered: 0 = corrupt behaviour, 1 = clean

    est = attribution_patching(m, clean, corrupt, metric)   # the same, estimated in one
                                                            # forward and one backward

    pp = path_patching(m, clean, corrupt, metric,           # sender -> receivers paths only
                       senders=[(9, "attn_z", h) for h in range(16)],
                       receivers=[(10, "attn_z", 7), (11, "attn_z", 2)])
    pp.patched, pp.effects  # (senders,): the clean run's metric with each sender's path
                            #   patched to corrupt, and its change from clean

Prompts of different lengths (``"The Louvre is in"`` vs ``"The Colosseum is in"``)
are patched at positions that correspond: ``tokens=[-1]`` counts from each prompt's
end, and a pair ``(clean_position, corrupt_position)`` names both.

``metric`` maps a prompt to a scalar value, e.g.
``lambda p: p[-1].logits[paris] - p[-1].logits[rome]`` (a two-number device-side
gather per variant, not a vocabulary row).

Activation patching runs one variant per (token, layer) site, all compiled into
one plan: the clean run first (one capture per layer serves every variant),
then every variant in one batched engine call.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Union

import torch

from ..frontend.model import Model, compute
from ..frontend.roots import Prompt


@dataclass
class PatchingResult:
    """Activation (or attribution) patching, one number per site (token, layer)."""
    patched: torch.Tensor           # (tokens, layers): the metric with that site patched
    clean: float                    # the metric of the clean run
    corrupt: float                  # the metric of the corrupt run
    tokens: Sequence                # the patched positions, as given
    layers: Sequence[int]

    @property
    def effects(self) -> torch.Tensor:
        """patched − corrupt: how far patching each site moves the metric."""
        return self.patched - self.corrupt

    @property
    def normalized(self) -> torch.Tensor:
        """The fraction of the clean behaviour recovered: 0 = corrupt, 1 = clean."""
        return (self.patched - self.corrupt) / (self.clean - self.corrupt)


def _prompt(m: Model, x: Union[str, Sequence[int], Prompt]) -> Prompt:
    return x if isinstance(x, Prompt) else m.prompt(x)


def _aligned(m: Model, clean, corrupt):
    c, k = _prompt(m, clean), _prompt(m, corrupt)
    if len(c) != len(k):
        raise ValueError(f"clean and corrupt must align token by token here: {len(c)} vs "
                         f"{len(k)} tokens (activation_patching takes tokens= for prompts of "
                         f"different lengths)")
    return c, k


def _positions(c: Prompt, k: Prompt, tokens) -> list:
    """(clean position, corrupt position) per patched token. Prompts of different
    lengths need a correspondence: negative positions (from each end) or pairs."""
    if tokens is None:
        if len(c) != len(k):
            raise ValueError(
                f"clean and corrupt have {len(c)} and {len(k)} tokens: say which positions "
                f"correspond with tokens=, counted from each prompt's end (tokens=[-1]) or "
                f"as (clean, corrupt) pairs")
        return [(t, t) for t in range(len(k))]
    out = []
    for t in tokens:
        if isinstance(t, tuple):
            out.append(t)
        elif t < 0 or len(c) == len(k):
            out.append((t, t))
        else:
            raise ValueError(f"position {t} is ambiguous for prompts of {len(c)} and {len(k)} "
                             f"tokens: count from the end ({t - len(k)}) or give a pair")
    return out


def activation_patching(m: Model, clean, corrupt, metric: Callable[[Prompt], object], *,
                        module: str = "resid_post", layers: Optional[Sequence[int]] = None,
                        tokens: Optional[Sequence[int]] = None) -> PatchingResult:
    """Patch each site of ``corrupt`` with ``clean``'s activation, one site at a
    time, all variants in one plan. ``tokens``: positions (negative ones count
    from each prompt's end) or (clean, corrupt) pairs; default every position
    of two prompts of equal length."""
    c, k = _prompt(m, clean), _prompt(m, corrupt)
    pairs = _positions(c, k, tokens)
    layers = list(range(m.n_layers) if layers is None else layers)
    variants = []
    for tc, tk in pairs:
        for l in layers:
            v = k.clone()                      # corrupt as it is, edits included
            v[tk][l][module] = c[tc][l][module]
            variants.append(metric(v))
    values = compute(metric(c), metric(k), *variants)
    patched = torch.stack([x.float().reshape(()) for x in values[2:]]).reshape(len(pairs), len(layers))
    shown = list(range(len(k))) if tokens is None else list(tokens)
    return PatchingResult(patched, float(values[0]), float(values[1]), shown, layers)


def attribution_patching(m: Model, clean, corrupt, metric: Callable[[Prompt], object], *,
                         module: str = "resid_post") -> PatchingResult:
    """The first-order estimate of every site's patching effect at once:
    (clean − corrupt activation) · d metric / d activation, at the corrupt run."""
    c, k = _aligned(m, clean, corrupt)
    site = lambda p: p[:, :][module]                     # noqa: E731  (tokens, layers, d)
    (g,) = torch.autograd.grad(metric(k), site(k))
    diff, base_c, base_k = compute(site(c) - site(k), metric(c), metric(k))
    est = (diff.float().to(g.device) * g.float()).sum(-1).cpu() + float(base_k)
    return PatchingResult(est, float(base_c), float(base_k),
                          list(range(len(k))), list(range(m.spec.n_layers)))


# ---------------------------------------------------------------------------
# Path patching
# ---------------------------------------------------------------------------

#: Within-layer execution order of the component sites path patching uses.
_ORDER = {"attn_z": 0, "attn_out": 1, "mlp_act": 2, "mlp_out": 3}
#: Which component output contains which site.
_INSIDE = {"attn_z": "attn_out", "mlp_act": "mlp_out"}


@dataclass
class PathPatchingResult:
    """Path patching, one number per sender."""
    patched: torch.Tensor           # (senders,): the clean metric with the sender's path patched
    clean: float
    corrupt: float
    senders: Sequence[Tuple]

    @property
    def effects(self) -> torch.Tensor:
        """patched − clean: how far each sender's path moves the metric."""
        return self.patched - self.clean

    @property
    def normalized(self) -> torch.Tensor:
        """0 = clean behaviour, 1 = corrupt behaviour (the path carries all of it)."""
        return (self.patched - self.clean) / (self.corrupt - self.clean)


def _site(p: Prompt, site: Tuple):
    """(layer, module) or (layer, module, head) -> a reference over every token."""
    ref = p[:, site[0]][site[1]]
    return ref[:, site[2]] if len(site) > 2 else ref


def _key(site: Tuple) -> Tuple[int, int]:
    if site[1] not in _ORDER:
        raise ValueError(f"path patching uses component sites {sorted(_ORDER)}, not {site[1]!r}")
    return site[0], _ORDER[site[1]]


def path_patching(m: Model, clean, corrupt, metric: Callable[[Prompt], object],
                  senders: Sequence[Tuple], receivers: Sequence[Tuple]) -> PathPatchingResult:
    """The effect of each sender on the metric through the receivers only
    (Wang et al., 2022). Sites are ``(layer, module)`` or ``(layer, "attn_z", head)``
    over every token, on ``attn_z``, ``attn_out``, ``mlp_act`` or ``mlp_out``.

    Per sender, on the clean prompt:
      1. the sender takes its corrupt value, and every attn_out / mlp_out after it
         and before the last receiver (other than those holding a receiver) is
         frozen at its clean value: the change reaches the receivers only
         through the residual stream, directly;
      2. a fresh clean run takes the receivers' values from (1); its metric is
         the sender's effect along those paths.
    Every sender's states run in three batched stages: clean and corrupt, the
    senders' frozen runs, the receivers' runs.
    """
    c, k = _aligned(m, clean, corrupt)
    receivers = list(receivers)
    last = max(_key(r) for r in receivers)
    # Component outputs that carry a receiver (or the sender) stay free.
    holders = {(r[0], _INSIDE.get(r[1], r[1])) for r in receivers}
    variants = []
    for s in senders:
        if not all(_key(s) < _key(r) for r in receivers):
            raise ValueError(f"every receiver must come after the sender {s}")
        free = holders | {(s[0], _INSIDE.get(s[1], s[1]))}
        frozen = c.clone()
        _site(frozen, s).copy_(_site(k, s))
        for layer in range(s[0], last[0] + 1):
            for module in ("attn_out", "mlp_out"):
                if _key(s) < (layer, _ORDER[module]) < last and (layer, module) not in free:
                    frozen[:, layer][module] = c[:, layer][module]
        final = c.clone()
        for r in receivers:
            _site(final, r).copy_(_site(frozen, r))
        variants.append(metric(final))
    values = compute(metric(c), metric(k), *variants)
    patched = torch.stack([x.float().reshape(()) for x in values[2:]])
    return PathPatchingResult(patched, float(values[0]), float(values[1]), list(senders))
