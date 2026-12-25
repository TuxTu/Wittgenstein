"""
Edits: what each kind of wire op does to the rows it selects. This is the one
definition; the torch and reference backends apply it as is, and the SGLang
runtime applies it in place on its fused residual path (tested against it).

    set            x' = v
    put            x' = v, and x where v is NaN    some of the features set, the rest left alone
    add            x' = x + v
    scale          x' = s · x                      s a number
    mul            x' = v ⊙ x                      a factor for every feature
    project_out    x' = x − (x·Bᵀ)·B               B (k, d) with orthonormal rows
    feature_set    x' = x + (v − f(x))·W_dec       SAE features clamped (witt.sae)
    feature_scale  x' = x + (s·f(x) − f(x))·W_dec
    lowrank        x' = x + (x·A + b)·B            (witt.lowrank)
    clamp          x' = x + Σᵢ (clamp(x·uᵢ, loᵢ, hiᵢ) − x·uᵢ)·uᵢ    u orthonormal rows:
                   the projection on each direction bounded (activation capping)
    add_normed     x' = x + ‖x‖·v                  a direction at the state's own scale
    route          router logits: expert e set to max(x) + ε (on) or min(x) − ε (off),
                   before the router's top-k (expert steering)
    block          attention knockout: query → key edges removed (attn_pattern only)
    feedback       embed[p] = source[p − 1]: the model's own state as the next input

Arithmetic is fp32, cast back to the site's dtype. Every function is out of
place and differentiable in x and in the value (the compiler passes a
``project_out`` basis and a ``block`` mask as constants).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from . import lowrank
from .sae import feature_delta


@dataclass(frozen=True)
class Kind:
    """What the rest of the framework needs to know about one kind of edit:
    its value, whether its change depends on the activation, where it applies.
    Adding a kind is one entry here, its arithmetic below (``apply``/``delta``),
    and its checks (``value_problem``); the compiler and backends read the rest."""

    name: str
    #: "none" (scale), "rows" (one row per position, or one for all: set, put, add, mul),
    #: "basis" (directions, orthonormalized by the compiler), "matrix" (one
    #: packed fp32 matrix), "mask" (block) or "source" (feedback reads a site).
    value: str
    #: Its change depends on the activation it edits: ``delta`` computes it.
    dependent: bool = False
    #: The one module it edits, if it edits one only.
    only_on: Optional[str] = None
    #: A patch can ask for it (feedback is the compiler's, for latent steps).
    patchable: bool = True

    @property
    def constant(self) -> bool:
        """Its value is a constant (a basis, a mask), never differentiated."""
        return self.value in ("basis", "mask")


KIND: Dict[str, Kind] = {k.name: k for k in (
    Kind("set", "rows"),
    Kind("put", "rows"),
    Kind("add", "rows"),
    Kind("scale", "none"),
    Kind("mul", "rows"),
    Kind("project_out", "basis", dependent=True),
    Kind("feature_set", "matrix", dependent=True),
    Kind("feature_scale", "matrix", dependent=True),
    Kind("lowrank", "matrix", dependent=True),
    Kind("clamp", "matrix", dependent=True),
    Kind("add_normed", "matrix", dependent=True),
    Kind("route", "matrix", dependent=True, only_on="router_logits"),
    Kind("block", "mask", only_on="attn_pattern"),
    Kind("feedback", "source", patchable=False),
)}

# Views of KIND that the rest of the code reads.
KINDS = tuple(KIND)
#: Edits whose value has one row per position (or one row for all of them).
ROW_VALUED = tuple(k for k, v in KIND.items() if v.value == "rows")
#: Edits whose change depends on the activation they edit. Their value is one
#: packed fp32 matrix, and ``delta`` computes the change.
DEPENDENT = tuple(k for k, v in KIND.items() if v.dependent)
#: Edits whose value is a set of directions the compiler orthonormalizes.
BASIS_VALUED = tuple(k for k, v in KIND.items() if v.value == "basis")

#: Modules that can be read but not edited (an edit of logits would only change sampling).
READ_ONLY = frozenset({"logits"})
#: Modules that take one kind of edit only: an attention pattern is edited by
#: blocking query → key edges, never by writing values; ``block`` edits nothing else.
ONLY = {"attn_pattern": frozenset({"block"})}
#: Edits that apply to one module only.
ONLY_ON = {k: v.only_on for k, v in KIND.items() if v.only_on and v.value != "mask"}


def delta(kind: str, x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """The change a dependent edit makes to rows x (n, d), fp32. ``matrix``: one
    for all of them, or (n, k, m), one for each."""
    if matrix.dim() == 3:
        return torch.func.vmap(lambda row, own: delta(kind, row[None], own)[0])(x, matrix)
    x = x.float()
    if kind == "project_out":
        b = matrix.float().reshape(-1, x.shape[1])
        return -(x @ b.T) @ b
    if kind == "lowrank":
        return lowrank.delta(x, matrix)
    if kind in ("feature_set", "feature_scale"):
        return feature_delta(x, matrix.float(), kind)
    m = matrix.float()
    if kind == "clamp":                       # rows [u | lo | hi]
        d = x.shape[1]
        u, lo, hi = m[:, :d], m[:, d], m[:, d + 1]
        p = x @ u.T
        return (torch.maximum(torch.minimum(p, hi), lo) - p) @ u
    if kind == "add_normed":                  # (1, d): v
        return x.norm(dim=-1, keepdim=True) * m.reshape(1, -1)
    if kind == "route":                       # (1, E + 1): a code per expert (+1 on, -1 off), ε
        code, eps = m.reshape(-1)[:-1], m.reshape(-1)[-1]
        on = x.max(-1, keepdim=True).values + eps
        off = x.min(-1, keepdim=True).values - eps
        return torch.where(code > 0, on, torch.where(code < 0, off, x)) - x
    raise ValueError(f"{kind} is not an activation-dependent edit")


def apply(kind: str, x: torch.Tensor, value: Optional[torch.Tensor] = None,
          scale: float = 1.0) -> torch.Tensor:
    """Rows x (n, d) after the edit, in x's dtype. ``value``: (d,) or (n, d) for
    set, put, add and mul, the packed matrix for dependent edits."""
    if kind == "set":
        return value.to(x.dtype).expand_as(x)
    if kind == "put":
        return torch.where(value.isnan(), x, value.to(x.dtype))
    if kind == "add":
        return (x.float() + value.float()).to(x.dtype)
    if kind == "scale":
        return (x.float() * scale).to(x.dtype)
    if kind == "mul":
        return (x.float() * value.float()).to(x.dtype)
    if kind in DEPENDENT:
        return (x.float() + delta(kind, x, value)).to(x.dtype)
    raise ValueError(f"{kind} does not edit rows")


# ---------------------------------------------------------------------------
# Checks, shared by the compiler and the wire validator
# ---------------------------------------------------------------------------

def site_problem(module: str, kind: str, cols=None) -> Optional[str]:
    """Why ``kind`` cannot edit ``module`` (or its feature slice ``cols``), or None."""
    if module in READ_ONLY:
        return f"{module} can be read, not edited"
    allowed = ONLY.get(module)
    if allowed is not None and kind not in allowed:
        return f"{module} takes only {sorted(allowed)} edits, not {kind!r}"
    if allowed is None and kind == "block":
        return f"block edits attention patterns (attn_pattern), not {module}"
    if kind == "block" and cols is not None:
        return "block takes the whole pattern; its mask selects heads and keys"
    if kind in ONLY_ON and module != ONLY_ON[kind]:
        return f"{kind} edits {ONLY_ON[kind]}, not {module}"
    if kind == "route" and cols is not None:
        return "route takes the whole router row"
    return None


def broadcasts(shape, target) -> bool:
    """Whether an edit value of ``shape`` broadcasts to its place's ``target``
    shape without changing it (torch's rule, aligned from the last axis)."""
    return len(shape) <= len(target) and all(
        a == b or a == 1 for a, b in zip(reversed(shape), reversed(target)))


def value_problem(kind: str, value: Optional[torch.Tensor], width: Optional[int], *,
                  n_heads: int = 0, count: Optional[int] = None) -> Optional[str]:
    """Why ``value`` cannot be the value of a ``kind`` edit on a site ``width``
    wide over ``count`` positions (None: open-ended), or None."""
    if kind in ("scale", "feedback"):
        return None
    if value is None:
        return f"{kind} needs a value"
    v = value
    if kind in ROW_VALUED:
        if v.dim() == 1:
            return None if v.shape[0] == width else f"{kind} value width {v.shape[0]} != site width {width}"
        if v.dim() != 2:
            return f"{kind} value must be 1-D or 2-D, got {v.dim()}-D"
        if count is None:
            return f"{kind} over open-ended positions needs a broadcast ({width},) value"
        return None if tuple(v.shape) == (count, width) else \
            f"{kind} value shape {tuple(v.shape)} != ({count}, {width})"
    if kind in BASIS_VALUED:
        b = v if v.dim() == 2 else v[None]
        if b.dim() != 2 or b.shape[1] != width:
            return f"{kind} basis must be (k, {width})"
        if not torch.allclose(b.float() @ b.float().T, torch.eye(b.shape[0]), atol=1e-4):
            return f"{kind} basis rows must be orthonormal"
        return None
    if kind == "block":
        return None if v.dim() == 2 and v.shape[0] == n_heads else \
            f"block needs a ({n_heads}, keys) mask by head and key position"
    shapes = {"clamp": (None, width + 2 if width else None), "add_normed": (1, width),
              "route": (1, width + 1 if width else None)}
    if kind in shapes:
        rows, cols = shapes[kind]
        if v.dim() != 2 or (rows is not None and v.shape[0] != rows) or v.shape[1] != cols:
            return f"{kind} needs a ({rows or 'k'}, {cols}) matrix, got {tuple(v.shape)}"
        return None
    packed = {"lowrank": (1, "low-rank intervention"), "feature_set": (3, "SAE"),
              "feature_scale": (3, "SAE")}.get(kind)
    if packed is None:
        return f"unknown edit {kind!r}; valid: {KINDS}"
    extra, what = packed
    if v.dim() != 2 or (v.shape[1] - extra) % 2:
        return f"{kind} needs a packed (k, 2d + {extra}) matrix (witt.{'lowrank' if extra == 1 else 'sae'})"
    if v.shape[1] != 2 * width + extra:
        return f"the {what} is for width {(v.shape[1] - extra) // 2}, the site has {width}"
    return None
