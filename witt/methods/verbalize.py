"""
Reading activations with a language model: write a hidden state into a prompt
and let a model describe it.

    s = m.prompt("Diana, Princess of Wales")
    t = m.prompt("Syria: Syria; Leonardo DiCaprio: Leonardo DiCaprio; x")
    gen = patchscope(s[-1][8].resid_post, t, layer=8)     # the state, in place of t's "x"
    gen.text

    # An explainer trained on injected vectors (activation oracles, natural
    # language autoencoders): the vector takes a placeholder token's place.
    c = explainer.chat([{"role": "user", "content": "<concept>㈎</concept>"}])
    inject(c, placeholders(c, token_id, left=..., right=...), vectors, norm=300.0)
    c.generate(256).text

A source may be another prompt's activation (the source runs first, in the
same plan) or a tensor computed anywhere, e.g. by another model.
``norm`` rescales each vector before it is written: to a fixed norm, or
"match" — to the norm of the state it replaces or is added to.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Union

import torch

from ..frontend.ref import ActivationRef
from ..frontend.roots import Prompt


def placeholders(prompt: Prompt, token_id: int, *, left: Optional[int] = None,
                 right: Optional[int] = None) -> List[int]:
    """Positions of ``token_id`` in the prompt, optionally only those between
    the given neighbour tokens (a placeholder must not match ordinary text)."""
    ids = prompt.token_ids
    return [i for i, t in enumerate(ids) if t == token_id
            and (left is None or (i > 0 and ids[i - 1] == left))
            and (right is None or (i + 1 < len(ids) and ids[i + 1] == right))]


def _rescaled(v, norm, current):
    if norm is None:
        return v
    unit = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if norm == "match":
        return unit * current.norm(dim=-1, keepdim=True)
    return unit * float(norm)


def inject(prompt: Prompt, positions: Sequence[int], vectors: torch.Tensor, *,
           layer: int = 0, module: str = "embed", mode: str = "set",
           norm: Union[None, float, str] = None) -> Prompt:
    """Write ``vectors`` (k, d), one per position, into ``module`` at ``layer``.
    ``mode``: "set" (x' = v) or "add" (x' = x + v). Returns the prompt."""
    positions = list(positions)
    if not positions:
        raise ValueError("no positions to inject at (is the placeholder in the prompt?)")
    if mode not in ("set", "add"):
        raise ValueError(f"mode is 'set' or 'add', not {mode!r}")
    vectors = vectors.reshape(-1, vectors.shape[-1]).float()
    if vectors.shape[0] != len(positions):
        raise ValueError(f"{vectors.shape[0]} vectors for {len(positions)} positions")
    site = prompt[positions][layer][module]
    current = site.clone() if norm == "match" else None    # the state as it is, before the edit
    value = _rescaled(vectors, norm, current)
    if mode == "set":
        site.copy_(value)
    else:
        site += value
    return prompt


def patchscope(source, target: Prompt, *, layer: int, position: int = -1,
               module: str = "resid_post", max_new_tokens: int = 16, norm=None, **generate):
    """Patchscopes (Ghandeharioun et al. 2024): ``target``'s state at
    (position, layer) is replaced by ``source`` (an activation or a (d,) tensor),
    and the target prompt continues from there. Returns the generation."""
    p = position + len(target) if position < 0 else position
    inject(target, [p], source if isinstance(source, ActivationRef) else torch.as_tensor(source),
           layer=layer, module=module, mode="set", norm=norm)
    return target.generate(max_new_tokens, **generate)
