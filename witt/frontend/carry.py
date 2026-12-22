"""
What a prompt hands on to one made from it: a branch of it (``p.clone()``), the
prompt with the tokens the model adds (``p.step()``), a chat with a message
more (``c.add_user(...)``).

The tokens of a prompt never change, so each of these is a new prompt. It
starts with the same edits, and with what is kept of the tokens the two begin
with: that is not computed again.

**Edits follow their tokens.** An edit is of certain tokens, and stays on them.
In a branch, and in a prompt that only got longer, they are where they were. A
chat is rendered anew with every message, and a template may move what it said
before (many leave the reasoning out of an answer once another message
follows), so ``Moved`` says where each token went. An edit of tokens that are
not there any more goes with them. An edit of every token (``witt.ALL``)
is one of the new tokens too. An edit of what a generation produces
(``witt.GEN``) is one of the tokens that were generated under it, and of what
the new prompt generates; not of a message somebody wrote.

**What is kept** (``witt.sheet``) is valid as far as the two prompts have the
same tokens from the start, and by the rectangular rule no edit further on
changes that.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .. import edits, ir


@dataclass
class Moved:
    """Where the tokens of a prompt are in another one made from it."""

    #: the first tokens of both are the same ones, up to this many
    shared: int
    #: of each token, and after the last of each token of the reply added: its
    #: place in the new prompt (None: it is not there)
    places: Sequence[Optional[int]]
    #: the new prompt's tokens that a generation of the old one produced: (first, end)
    reply: Optional[Tuple[int, int]] = None
    #: ... that generation: (the number of edits it was made under, its name:
    #: None when it was fed states, ``latent``, so what it computed is not of these tokens)
    run: Optional[Tuple[int, Optional[str]]] = None
    #: whether that generation ended there: the tokens it might have had after
    #: that will not come (else the new prompt goes on where it stopped)
    ended: bool = False


def hand_on(old, new, moved: Optional[Moved] = None) -> None:
    """Give ``new`` the edits of ``old`` and what is kept of the tokens they
    share. ``moved``: None when the tokens are the same ones (a branch)."""
    src, dst = old._ir_prompt, new._ir_prompt
    new._keep = list(old._keep)                  # what the edits' values read, ``old`` too if they do
    copy = old._model.executor.copy
    if moved is None:
        for patch in src.patches:
            dst.patches.append(dataclasses.replace(
                patch, region=dataclasses.replace(patch.region, prompt=dst.id)))
        dst.lowered = src.lowered                # the same edits, translated once
        copy(src, dst)
        return
    n, end = len(src), len(dst)
    times: Dict[int, int] = {0: 0}               # which edit of the new prompt each one is
    same = True                                  # every edit is where it was
    for i, patch in enumerate(src.patches):
        for tokens, rows in _tokens(patch.region.tokens, n, end, moved,
                                    made_under=moved.run is not None and i < moved.run[0]):
            value = patch.value
            if rows is not None:                 # some of its tokens are gone, and their rows with them
                value = _of_rows(patch, rows)
            if patch.op == "block" and not _stays(moved.places):
                value = ir.Apply(_moved_keys, (value, list(moved.places), end))
            stays = value is patch.value and _absolute(patch.region.tokens, n) == tokens
            same &= stays
            region = dataclasses.replace(patch.region, prompt=dst.id, tokens=tokens)
            dst.patches.append(dataclasses.replace(patch, region=region, value=value,
                                                   mark=patch.mark if stays else ir.Mark()))
            times.setdefault(i + 1, len(dst.patches))
    if same and len(dst.patches) == len(src.patches):
        dst.lowered = src.lowered
    copy(src, dst, moved.shared, times, moved.run)


# ---------------------------------------------------------------------------
# The tokens of an edit, in the new prompt
# ---------------------------------------------------------------------------

def _absolute(s: ir.Sel, n: int) -> ir.Sel:
    """A selection with its tokens counted from the start (``p[-1]`` of n tokens is n - 1)."""
    if isinstance(s, ir.Index):
        return ir.Index(s.i + n) if s.i < 0 else s
    if isinstance(s, ir.Items):
        return ir.Items([i + n if i < 0 else i for i in s.items])
    return s


def _tokens(s: ir.Sel, n: int, end: int, moved: Moved,
            made_under: bool) -> List[Tuple[ir.Sel, Optional[List[int]]]]:
    """Where an edit of the tokens ``s`` of an n-token prompt goes in the new
    one, of ``end`` tokens: a selection, and which of its tokens it has kept
    (None: all). Nowhere when its tokens are gone; at two places when it was of
    generated tokens and others come between those and the next ones.
    ``made_under``: the reply was generated under this edit."""
    places, reply = moved.places, moved.reply if made_under else None
    s = _absolute(s, n)
    if isinstance(s, ir.Slice) and s.stop is None:
        if s.start < n:                          # from one of its tokens on (witt.ALL: from the first)
            first = next((p for p in places[s.start:n] if p is not None), None)
            return [(ir.Slice(end if first is None else first, None), None)]
        if reply is None or reply[0] >= reply[1]:
            return [(ir.Slice(end, None), None)]
        if reply[1] >= end:                      # nothing after what was generated: it goes on
            return [(ir.Slice(reply[0], None), None)]
        return [(ir.Slice(*reply), None), (ir.Slice(end, None), None)]

    def place(t: int) -> Optional[int]:
        if t < n:
            return places[t]
        if not made_under:                       # a token to be generated: as far from the end as it was
            return t - n + end
        if t < len(places):
            return places[t]
        return None if moved.ended else t - len(places) + end

    if isinstance(s, ir.Index):
        at = place(s.i)
        return [] if at is None else [(ir.Index(at), None)]
    items = range(s.start, s.stop) if isinstance(s, ir.Slice) else s.items
    at = [place(t) for t in items]
    rows = [j for j, p in enumerate(at) if p is not None]
    if not rows:                                 # gone (or an edit of no tokens, which stays one)
        return [(s, None)] if not len(items) else []
    at = [at[j] for j in rows]
    run = isinstance(s, ir.Slice) and at[-1] - at[0] == len(at) - 1
    return [(ir.Slice(at[0], at[-1] + 1) if run else ir.Items(at),
             None if len(rows) == len(items) else rows)]


# ---------------------------------------------------------------------------
# The value of an edit whose tokens moved
# ---------------------------------------------------------------------------

def _of_rows(patch: ir.Patch, rows: List[int]):
    """An edit's value for some of its tokens: their rows, if it has one a token."""
    if patch.op not in edits.ROW_VALUED:
        return patch.value                       # the same for every token
    axes = 2 + (not patch.region.layers.is_scalar)
    return ir.Apply(_rows, (patch.value, rows, axes))


def _rows(value: torch.Tensor, rows: List[int], axes: int) -> torch.Tensor:
    """``value`` as (tokens, layers?, width) at some of the tokens. One of fewer
    axes, or of one row, is the same for all of them."""
    return value[rows] if value.dim() == axes and value.shape[0] != 1 else value


def _stays(places: Sequence[Optional[int]]) -> bool:
    return all(p == i for i, p in enumerate(places))


def _moved_keys(mask: torch.Tensor, places: Sequence[Optional[int]], end: int) -> torch.Tensor:
    """A (heads, keys) mask of blocked keys, by the keys' new places. A key it
    does not name stays open."""
    out = mask.new_zeros(mask.shape[0], end)
    old = [i for i, p in enumerate(places[:mask.shape[1]]) if p is not None]
    out[:, [places[i] for i in old]] = mask[:, old]
    return out


__all__ = ["Moved", "hand_on"]
