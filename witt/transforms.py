"""
Read transforms: reductions applied to a capture where the activation lives,
before it leaves the device. One definition, used by the SGLang and torch
backends (the reference oracle reads raw activations only).

    project(B)      x @ Bᵀ             (n, d) -> (n, k)   probe / direction readouts
    gather(idx)     x[:, idx]          (n, d) -> (n, k)   chosen features or token logits
    logprob(idx)    log_softmax(x)[:, idx]                 chosen tokens' log-probabilities
    next_logprob    log_softmax(x)[i, next token of row i] (n, d) -> (n, 1)
                    the teacher-forced log-probability of the token that follows
                    each position; NaN where no next token was computed
    topk(k)         [values, indices] of the k largest     (n, d) -> (n, 2k)
                    (indices as fp32: exact below 2^24, any vocabulary)
    top_logprob(k)  the same of log_softmax(x): the k likeliest tokens
    features(enc)   JumpReLU(x @ Wᵀ + b, θ)  (n, d) -> (n, k)   SAE feature activations
                    (enc = witt.SAE.encoder(ids): the chosen features only)
    lens(T, then)   logits of a residual-stream row: final norm and unembedding
                    (logit lens), after x + x·A + b when a translator T = [A; b]
                    is given (tuned lens); ``then`` reduces the logits

A projection onto k directions moves d/k times fewer bytes; a token
log-probability moves one number instead of a vocabulary-sized row. A lens runs
in row chunks, so its vocabulary-sized logits never exist for more than
LENS_CHUNK rows at a time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .core.sites import STREAM_MODULES

KINDS = ("project", "gather", "logprob", "next_logprob", "topk", "top_logprob", "features", "lens")
#: The k largest entries of a row, and where they are.
TOP = ("topk", "top_logprob")
#: Reductions of a next-token distribution: they read logits, whole (directly,
#: or through a lens), and give one number per row.
OF_LOGITS = ("next_logprob",)
#: Reductions that need the token after each row (to score it).
NEEDS_NEXT_TOKEN = ("next_logprob",)
LENS_CHUNK = 1024

#: (rows (n, d), translator or None, vocabulary ids or None) -> logits (n, V),
#: or with ids only theirs (n, k); supplied by the backend.
LensFn = Callable[[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]], torch.Tensor]


def _arg_key(a: Optional[torch.Tensor]):
    """Index arguments compare by content (every request builds its own); float
    arguments (a basis, an SAE encoder, a translator) by the memory they view,
    so the same tensor, or a view of it, is the same argument without hashing
    megabytes; its in-place version counter is part of the key, so a tensor
    modified in place is another argument."""
    if a is None:
        return None
    if not a.is_floating_point():
        return tuple(a.shape), a.cpu().numpy().tobytes()
    from .packing import memory_key, version
    return memory_key(a), version(a)


@dataclass(frozen=True, eq=False)
class Transform:
    """A reduction of a read. Equal transforms (same kind, size, chain and
    arguments, see ``_arg_key``) are one capture and one cache entry."""
    kind: str
    arg: Optional[torch.Tensor] = None    # (k, d) basis, (k, d + 2) SAE encoder,
    #                                       (d + 1, d) lens translator, or int64 indices
    size: int = 0                         # topk, top_logprob: k
    then: Optional["Transform"] = None    # lens: the reduction of its logits

    def __post_init__(self):
        self._key()                                      # its arguments, as they are now

    def _key(self):
        k = self.__dict__.get("_k")
        if k is None:
            k = (self.kind, self.size, _arg_key(self.arg), None if self.then is None else self.then._key())
            object.__setattr__(self, "_k", k)
        return k

    def __eq__(self, other) -> bool:
        return self is other or (isinstance(other, Transform) and self._key() == other._key())

    def __hash__(self) -> int:
        h = self.__dict__.get("_h")                      # a capture key is hashed at every lookup
        if h is None:
            h = hash(self._key())
            object.__setattr__(self, "_h", h)
        return h

    def stale(self) -> Optional[str]:
        """Why this transform can no longer be applied as written, or None: a
        float argument was modified in place after the transform was made."""
        from .packing import version
        self._key()                                      # the versions it was made with
        for t in self.chain():
            a = t.arg
            if a is not None and a.is_floating_point() and version(a) != t.__dict__["_k"][2][1]:
                return (f"the argument of {t.kind} (shape {tuple(a.shape)}) was modified in place "
                        f"after the operation was written; pass a copy (x.clone()) where you used it")
        return None

    def describe(self) -> str:
        """``lens>topk3``: the chain's kinds (and sizes)."""
        return ">".join(t.kind + (str(t.size) if t.size else "") for t in self.chain())

    @classmethod
    def project(cls, basis: torch.Tensor) -> "Transform":
        return cls("project", basis if basis.dim() == 2 else basis[None])

    @classmethod
    def gather(cls, idx) -> "Transform":
        return cls("gather", torch.as_tensor(idx, dtype=torch.int64).flatten())

    @classmethod
    def logprob(cls, idx) -> "Transform":
        return cls("logprob", torch.as_tensor(idx, dtype=torch.int64).flatten())

    @classmethod
    def next_logprob(cls) -> "Transform":
        return cls("next_logprob")

    @classmethod
    def topk(cls, k: int) -> "Transform":
        return cls("topk", size=int(k))

    @classmethod
    def top_logprob(cls, k: int) -> "Transform":
        return cls("top_logprob", size=int(k))

    @classmethod
    def features(cls, encoder: torch.Tensor) -> "Transform":
        """SAE feature activations; ``encoder`` is ``SAE.encoder(ids)``: (k, d + 2)."""
        return cls("features", encoder)

    @classmethod
    def lens(cls, translator: Optional[torch.Tensor] = None,
             then: Optional["Transform"] = None) -> "Transform":
        """Logits of a residual-stream row; ``translator`` (d + 1, d) is a tuned
        lens's [A; b] (x + x·A + b), ``then`` a reduction of the logits."""
        if then is not None and then.kind == "lens":
            raise ValueError("a lens cannot follow a lens")
        return cls("lens", translator, then=then)

    # -- the chain -------------------------------------------------------------------
    def chain(self) -> List["Transform"]:
        out, t = [], self
        while t is not None:
            out.append(t)
            t = t.then
        return out

    @property
    def last(self) -> "Transform":
        return self.chain()[-1]

    def tensors(self) -> List[Optional[torch.Tensor]]:
        """Every argument along the chain, in order (what a backend moves to its device)."""
        return [t.arg for t in self.chain()]

    def width(self, d: int, vocab: Optional[int] = None) -> int:
        """Columns of the output for a d-wide capture (``vocab``: a lens's logits)."""
        if self.kind == "lens":
            return vocab if self.then is None else self.then.width(vocab)
        if self.kind in OF_LOGITS:
            return 1
        if self.kind in TOP:
            return 2 * self.size
        return self.arg.shape[0]

    def signature(self) -> Tuple[Tuple[str, int], ...]:
        return tuple((t.kind, t.size) for t in self.chain())

    @property
    def needs_next_token(self) -> bool:
        """It scores the token after each row (directly or through a lens): the
        backend must know that token, which a live read or the engines' lens
        path does not."""
        return self.last.kind in NEEDS_NEXT_TOKEN

    @property
    def of_vector(self) -> bool:
        """It is computed from the vector alone, so it can be applied to one that
        is kept: not a lens (it takes the model's head), nor a score of the
        token after it."""
        return self.kind != "lens" and not self.needs_next_token

    def site_problem(self, module: str, cols=None) -> Optional[str]:
        """Why this transform cannot read ``module`` (or its slice ``cols``), or None:
        a lens reads the residual stream, whole; a reduction of the next-token
        distribution (``OF_LOGITS``) reads logits (directly or through a lens), whole."""
        if self.kind == "lens":
            if module not in STREAM_MODULES:
                return f"a lens reads the residual stream ({sorted(STREAM_MODULES)}), not {module}"
            if cols is not None:
                return "a lens needs the whole stream, not a feature slice"
        elif self.kind in OF_LOGITS and (module != "logits" or cols is not None):
            return f"{self.kind} reduces the next-token distribution: it reads logits, whole, not {module}"
        return None

    def check(self, d: int, vocab: Optional[int] = None) -> Optional[str]:
        """Why this transform cannot apply to a d-wide capture, or None. ``vocab``
        is the width of the logits a lens produces."""
        if self.kind not in KINDS:
            return f"unknown transform {self.kind!r}; valid: {KINDS}"
        if self.kind == "lens":
            if self.arg is not None and tuple(self.arg.shape) != (d + 1, d):
                return f"a lens translator is ({d + 1}, {d}): [A; b]"
            if not vocab:
                return "the model's vocabulary size is unknown: no lens"
            return None if self.then is None else self.then.check(vocab)
        if self.then is not None:
            return f"only a lens is followed by another transform, not {self.kind}"
        if self.kind == "project":
            if self.arg is None or self.arg.dim() != 2 or self.arg.shape[1] != d:
                return f"project needs a (k, {d}) basis"
        elif self.kind == "features":
            if self.arg is None or self.arg.dim() != 2 or self.arg.shape[1] != d + 2:
                return f"features needs a packed (k, {d + 2}) SAE encoder"
        elif self.kind in TOP:
            if not 0 < self.size <= d:
                return f"{self.kind} needs 0 < k <= {d}"
        elif self.kind in ("gather", "logprob"):
            if self.arg is None or self.arg.numel() == 0:
                return f"{self.kind} needs indices"
            if int(self.arg.min()) < 0 or int(self.arg.max()) >= d:
                return f"{self.kind} indices out of range for width {d}"
        return None

    def to_payload(self) -> Dict[str, Any]:
        return {"kind": self.kind, "arg": self.arg, "size": self.size,
                "then": None if self.then is None else self.then.to_payload()}

    @classmethod
    def from_payload(cls, d: Optional[Dict[str, Any]]) -> Optional["Transform"]:
        if d is None:
            return None
        return cls(d["kind"], d["arg"], d.get("size", 0), cls.from_payload(d.get("then")))


def apply(t: Optional[Transform], x: torch.Tensor, next_ids: Optional[torch.Tensor] = None,
          args: Optional[Sequence[Optional[torch.Tensor]]] = None,
          lens: Optional[LensFn] = None) -> torch.Tensor:
    """Apply a transform to captured rows x (n, d). ``args`` are t.tensors()
    already on x's device (backends cache them there); ``next_ids`` (n,) holds
    the token that follows each row, -1 where unknown; ``lens`` maps rows to
    logits, for backends that serve lens reads."""
    if t is None:
        return x
    args = t.tensors() if args is None else args
    if t.kind == "lens":
        if lens is None:
            raise ValueError("this backend cannot apply a lens")
        ids = head_rows(t.then, args[1:])
        if ids is not None:                        # only the gathered tokens' logits
            return lens(x, args[0], ids)
        out = []
        for i in range(0, max(x.shape[0], 1), LENS_CHUNK):
            z = lens(x[i:i + LENS_CHUNK], args[0])
            nxt = None if next_ids is None else next_ids[i:i + LENS_CHUNK]
            out.append(apply(t.then, z, nxt, args[1:]))
        return out[0] if len(out) == 1 else torch.cat(out)
    a = args[0]
    if t.kind == "project":
        return x.float() @ a.float().T
    if t.kind == "features":
        from .sae import activations
        return activations(x, a.float())
    if t.kind == "gather":
        return x.index_select(1, a)
    if t.kind in TOP:
        v, i = x.topk(t.size, dim=1)                # in x's dtype: the same entries, sooner
        v = v.float()
        if t.kind == "top_logprob":
            v = v - torch.logsumexp(x.float(), dim=1, keepdim=True)
        return torch.cat([v, i.float()], dim=1)
    if t.kind == "logprob":
        return torch.log_softmax(x.float(), dim=-1).index_select(1, a)
    if t.kind == "next_logprob":
        known = next_ids >= 0
        out = torch.log_softmax(x.float(), dim=-1).gather(1, next_ids.clamp_min(0)[:, None])
        return torch.where(known[:, None], out, torch.full_like(out, float("nan")))
    raise ValueError(f"unknown transform {t.kind!r}; valid: {KINDS}")


def head_rows(t: Optional[Transform], args: Sequence[Optional[torch.Tensor]],
              cols: Optional[Tuple[int, int]] = None) -> Optional[torch.Tensor]:
    """The LM-head rows a logits read through ``t`` needs, when it needs only
    some: a gather's vocabulary ids (past a column slice's start), whose logits
    take (n, k) of the head's work instead of (n, V). None: the read needs
    whole rows of logits (a normalizer, a top-k, the logits themselves)."""
    if t is None or t.kind != "gather" or t.then is not None:
        return None
    ids = args[0]
    return ids if not cols or cols[0] == 0 else ids + cols[0]


def translate(x: torch.Tensor, translator: Optional[torch.Tensor]) -> torch.Tensor:
    """A tuned lens's affine step, x + x·A + b, in fp32, back in x's dtype."""
    if translator is None:
        return x
    xf = x.float()
    return (xf + xf @ translator[:-1].float() + translator[-1].float()).to(x.dtype)
