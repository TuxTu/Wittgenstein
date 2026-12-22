"""The protocol every backend implements: run wire programs, return captures."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import torch

from ..core.sites import ModelSpec
from ..errors import BackendError
from ..ir import GREEDY, Sampling
from ..wire import WireProgram, WireResult

__all__ = ["Backend", "BackendError", "BackendRequest", "BackendResult"]


@dataclass
class BackendRequest:
    input_ids: List[int]
    program: WireProgram
    max_new_tokens: int = 0
    sampling: Sampling = GREEDY
    stop: Tuple[int, ...] = ()                   # token ids that end the generation


@dataclass
class BackendResult:
    output_ids: List[int]
    result: WireResult
    meta: Dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    """Serving engines also have ``release(tags)`` / ``resume(tags)``: hand GPU
    memory back while another backend runs on the same GPU, and take it again."""

    spec: ModelSpec

    def execute(self, requests: Sequence[BackendRequest],
                on_rows: Optional[Callable[[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]], None]] = None,
                ) -> List[BackendResult]:
        """Run every request (a backend may batch them) and return results in order.

        Semantics every backend must honour, so results agree across backends:
        n tokens are generated: ``max_new_tokens`` (no early stop at EOS), or fewer
        when one of ``stop`` is generated first, which is then the last of them;
        positions ``[0, len(input_ids) + max(n, 1) - 1)`` are computed;
        captures cover the requested positions within that range, in ascending order.

        ``on_rows(i, rows)``: request i's live reads (``WireRead.live``) as its
        forwards compute them, as soon as each forward's rows are on the host:
        ``rows[name] = (positions, data)``, and ``rows[TOKENS]`` the input token
        at each of those positions. Per request, in forward order (an engine
        may hand over several forwards' rows at once); every live row is
        delivered before ``execute`` returns (and is in the results too).
        """
        ...
