"""
Values over many items, one batch at a time.

    for values in per_batch(m, texts, 32, lambda p: p[-1][12].resid_post):
        ...                                  # one computed value an item of the batch

Each batch is one plan. An item given as text or token ids is made into a
prompt for its batch alone: it is released when the batch is computed, and what
the store kept of it goes too, so memory is one batch whatever the number of
items. A prompt or a generation given as such is the caller's, and keeps what
was read of it.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Iterator, List

from ..frontend.model import Model

#: What the values of one plan may take together, where a helper chooses how much to read at once.
AT_ONCE_BYTES = 1 << 30


def batches(items: Iterable, n: int) -> Iterator[List]:
    batch = []
    for x in items:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def per_batch(m: Model, items: Iterable, batch: int, read: Callable[[Any], Any],
              own: bool = True) -> Iterator[List]:
    """``read(item)`` computed for every item, a list a batch: a lazy value, or
    a structure of them, which comes back as the same structure (None as None).
    ``own`` False: the caller does not change the values, and gets no copy."""
    for chunk in batches(items, batch):
        owned = [m.prompt(x) if isinstance(x, (str, list, tuple)) else x for x in chunk]
        values = m._compute([read(x) for x in owned], own)
        del owned                                # before the next batch is made, and while this one is used
        yield values
        del values                               # while the next one is computed


def at_once(nbytes: int) -> int:
    """How many values of ``nbytes`` each to compute in one plan."""
    return max(1, AT_ONCE_BYTES // max(1, nbytes))
