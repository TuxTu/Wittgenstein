"""
Dataset-scale activation collection, streamed to disk.

    collect(m, texts, {"h12": lambda p: p[:, 12].resid_post}, "acts/", batch=256)

writes ``acts/shard-00000.safetensors`` … with, per name, the rows of every
prompt concatenated along the first axis, plus ``<name>.offsets`` (int64,
prompt i's rows are offsets[i]:offsets[i+1]). Shards hold ``batch`` prompts. One
is written while the next is computed, so memory is bounded by two batches
whatever the dataset size. A read can be reduced on the device first
(``x @ B.T`` for probe coordinates), which shrinks both the transfer and the
shard by d/k.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Callable, Dict, Iterable, List, Sequence, Union

import torch

from ..frontend.model import Model
from .batches import per_batch


def collect(m: Model, texts: Iterable[Union[str, Sequence[int]]],
            select: Dict[str, Callable], out_dir: str, *, batch: int = 256,
            dtype: torch.dtype = torch.bfloat16) -> List[str]:
    """Compute ``select[name](prompt)`` for every prompt, one plan per batch, and
    write each batch as a safetensors shard. Returns the shard paths."""
    from safetensors.torch import save_file

    def save(values: List[Dict[str, torch.Tensor]], path: str) -> None:
        tensors: Dict[str, torch.Tensor] = {}
        for name in select:
            rows = [v[name].detach() for v in values]
            rows = [r[None] if r.dim() <= 1 else r for r in rows]
            lengths = torch.tensor([0] + [r.shape[0] for r in rows])
            data = torch.cat(rows)
            tensors[name] = data.to(dtype) if data.is_floating_point() else data
            tensors[f"{name}.offsets"] = torch.cumsum(lengths, 0)
        save_file(tensors, path, metadata={"prompts": json.dumps(len(values)), "model": m.path})

    os.makedirs(out_dir, exist_ok=True)
    paths, behind = [], _Behind()
    try:
        for values in per_batch(m, texts, batch, lambda p: {n: f(p) for n, f in select.items()}, own=False):
            paths.append(os.path.join(out_dir, f"shard-{len(paths):05d}.safetensors"))
            behind.run(save, values, paths[-1])
            del values                                   # it goes when it is written
    finally:
        behind.wait()
    return paths


class _Behind:
    """Runs a function in a thread while the caller goes on, one at a time: the
    next, and ``wait``, wait for it, and raise what it raised."""

    def __init__(self) -> None:
        self._thread, self._error = None, None

    def run(self, fn: Callable, *args) -> None:
        def work():
            try:
                fn(*args)
            except BaseException as e:  # noqa: BLE001 — raised in the caller
                self._error = e

        self.wait()
        self._thread = threading.Thread(target=work, name="witt-save")
        self._thread.start()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
        error, self._thread, self._error = self._error, None, None
        if error is not None:
            raise error
