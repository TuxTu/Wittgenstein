"""
Low-rank interventions: an affine function of the activation, added through a
rank-r bottleneck,

    x' = x + (x·A + b)·B          A (d, r), b (r,), B (r, d)

the shape of learned representation interventions (ReFT's LoReFT is
A = (W − R)ᵀ, B = R with orthonormal R). Unlike a steering vector, the change
depends on the activation it is applied to. Its parameters can require grad:
the state then runs on the torch backend, and a rollout on the engine applies
them as constants.

On the wire the three travel as one (r, 2d + 1) pack: rows [Aᵀ | b | B].
"""
from __future__ import annotations

import torch


def pack(a: torch.Tensor, b: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """(r, 2d + 1); differentiable in a, b and B."""
    d, r = a.shape
    if tuple(b.shape) != (r,) or tuple(B.shape) != (r, d):
        raise ValueError(f"A (d, r), b (r,), B (r, d): got {tuple(a.shape)}, "
                         f"{tuple(b.shape)}, {tuple(B.shape)}")
    return torch.cat([a.T, b[:, None], B], dim=1)


def delta(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    """The change to x (n, d): (x·A + b)·B, fp32."""
    d = x.shape[1]
    p = packed.float()
    return (x.float() @ p[:, :d].T + p[:, d]) @ p[:, d + 1:]
