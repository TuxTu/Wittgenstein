"""
One forward pass's work in the torch backend: which rows of the padded batch
each request's edits and reads touch, and what runs when a hook reaches their
site.

Rows: requests are left-padded to a common length, and a forward covers W of
those columns starting at s, so absolute position p of request b is row
b·W + pad_b + p − s of its flattened activations. Edits are out of place: a site's rows
are cloned once and edited, so autograd sees one CopySlices per site. Reads at
one site that share a transform run it once over all their rows (one LM head or
lens per site and step); logits reductions run in chunks, checkpointed under
autograd, so no vocabulary-wide row waits for backward.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from ... import edits, transforms
from ...wire import WireOp, WireRead, computed_limit
from ..base import BackendRequest

Site = Tuple[int, str]

#: In next-token ids: the token sampled right after this forward (filled in by ``collect``).
SAMPLED = -2


class Cell:
    """A fed-back state in flight: the source writes it in one forward, the embed
    edit of a later one reads it. A reference, not a buffer written in place, so
    under autograd the chain of fed states stays on the graph."""

    __slots__ = ("value",)

    def __init__(self):
        self.value: Optional[torch.Tensor] = None


@dataclass
class PlannedEdit:
    op: WireOp
    rows: torch.Tensor                 # flat row indices, on the device
    value: Optional[torch.Tensor]      # (n, d) aligned with rows, (d,) broadcast, or a matrix
    cell: Optional[Cell] = None        # feedback: value is the cell's, bound on first use
    positions: Optional[torch.Tensor] = None   # block: absolute query positions, on CPU
    key_offset: int = 0                        # block: the request's first key column
    keys: int = 0                              # block: key positions the run computes


@dataclass
class PlannedRead:
    req: int
    read: WireRead
    rows: torch.Tensor
    positions: torch.Tensor            # absolute positions, on CPU
    next_ids: Optional[torch.Tensor] = None   # next_logprob reads: the following tokens
    probe: Optional[torch.Tensor] = None      # grad reads: reused when the layer is recomputed
    key_offset: int = 0                       # attn_pattern: the request's first key column
    keys: int = 0                             # attn_pattern: key positions the run computes
    sink: Optional[Cell] = None               # feedback: the row goes here, for a later forward


class Stop(Exception):
    """Raised after the last layer a forward needs: the rest of the model is skipped."""


@dataclass
class Forward:
    unembed: Callable[..., torch.Tensor]       # normed rows (, vocabulary ids) -> logits
    lens: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor]   # stream rows -> logits
    stop_after: Optional[int] = None    # the last layer anything needs, when nothing later
    #                                     does (n_layers: the final norm; the LM head never runs)
    checkpoint: bool = False            # decoder layers recompute during backward
    recomputing: bool = False           # inside such a recomputation
    attention: Optional[str] = None     # the attention implementation it needs (eager: patterns)
    edits: Dict[Site, List[PlannedEdit]] = field(default_factory=dict)
    captures: Dict[Site, List[PlannedRead]] = field(default_factory=dict)
    layer_input: Dict[int, torch.Tensor] = field(default_factory=dict)
    out: List[Tuple[PlannedRead, torch.Tensor]] = field(default_factory=list)
    deferred: List[Tuple[PlannedRead, torch.Tensor]] = field(default_factory=list)  # awaiting next ids
    probes: List[Tuple[PlannedRead, torch.Tensor]] = field(default_factory=list)

    def busy(self, site: Site) -> bool:
        return site in self.edits or site in self.captures

    # -- at a site --------------------------------------------------------------
    def apply(self, site: Site, x: torch.Tensor) -> torch.Tensor:
        """The site's edits, on a clone of x."""
        ops = self.edits.get(site)
        if not ops:
            return x
        y = _rows(x).clone()
        for e in ops:
            _edit(y, e)
        return y.view(x.shape)

    def observe(self, site: Site, x: torch.Tensor, residual: Optional[torch.Tensor] = None):
        """Probes and reads at a site. With ``residual``, x is the component
        joining it and the site is the stream residual + x."""
        caps = self.captures.get(site)
        if not caps:
            return x
        flat = _rows(x)
        for cap in caps:
            if cap.rows.device != flat.device:
                cap.rows = cap.rows.to(flat.device)
        for cap in caps:
            if cap.read.grad:
                probe = cap.probe
                if probe is None:
                    width = flat.shape[1] if cap.read.cols is None else cap.read.cols[1] - cap.read.cols[0]
                    probe = cap.probe = torch.zeros(len(cap.rows), width, dtype=flat.dtype,
                                                    device=flat.device, requires_grad=True)
                    self.probes.append((cap, probe))
                pad = probe if cap.read.cols is None else F.pad(
                    probe, (cap.read.cols[0], flat.shape[1] - cap.read.cols[1]))
                flat = flat.index_add(0, cap.rows, pad)
        stream = flat if residual is None else _rows(residual) + flat
        self.capture_all(caps, stream)
        return flat.view(x.shape)

    def capture_all(self, caps: List[PlannedRead], source: torch.Tensor, logits: bool = False) -> None:
        """Reads at one site. Reads with the same feature slice and transform run
        it once over all their rows. ``logits``: source rows are the final norm's
        output; with a reduction they go through the LM head in chunks."""
        groups: Dict[tuple, List[PlannedRead]] = {}
        for cap in caps:
            groups.setdefault(_group_key(cap), []).append(cap)
        for (cols, deferred, _), members in groups.items():
            rows = members[0].rows if len(members) == 1 else torch.cat([c.rows for c in members])
            x = source.index_select(0, rows.to(source.device))
            if members[0].sink is not None:           # a fed-back state, for a later forward
                if not self.recomputing:
                    members[0].sink.value = x[-1]
                continue
            r = members[0].read
            if deferred or r.transform is None:
                if logits:
                    x = self.unembed(x)
                for cap, part in zip(members, x.split([len(c.rows) for c in members])):
                    self.capture(cap, part)
                continue
            ids = None
            if members[0].next_ids is not None:
                ids = torch.cat([c.next_ids for c in members])
            out = self._reduce_logits(r, x, ids) if logits else self._transform(r, _cols(x, cols), ids)
            if not self.recomputing:
                for cap, part in zip(members, out.split([len(c.rows) for c in members])):
                    self.out.append((cap, part))

    def capture(self, cap: PlannedRead, rows: torch.Tensor) -> None:
        r = cap.read
        if r.cols is not None:
            rows = rows[:, r.cols[0]:r.cols[1]]
        if cap.next_ids is not None and bool((cap.next_ids == SAMPLED).any()):
            self.deferred.append((cap, rows))       # its next token is sampled later
            return
        out = self._transform(r, rows, cap.next_ids)    # recomputed too: the same saved tensors
        if not self.recomputing:
            self.out.append((cap, out))

    def _reduce_logits(self, r: WireRead, normed: torch.Tensor, ids) -> torch.Tensor:
        vocab = transforms.head_rows(r.transform, r.transform.tensors(), r.cols)

        def piece(x, nxt):
            if vocab is not None:                  # only the gathered tokens' logits
                return self.unembed(x, vocab)
            return self._transform(r, _cols(self.unembed(x), r.cols), nxt)

        grad = torch.is_grad_enabled() and normed.requires_grad
        n, out = transforms.LENS_CHUNK, []
        for i in range(0, max(normed.shape[0], 1), n):
            x, nxt = normed[i:i + n], None if ids is None else ids[i:i + n]
            out.append(_checkpoint(piece, x, nxt, use_reentrant=False) if grad else piece(x, nxt))
        return out[0] if len(out) == 1 else torch.cat(out)

    def _transform(self, r: WireRead, rows: torch.Tensor, next_ids) -> torch.Tensor:
        t = r.transform
        if t is None:
            return rows
        args = [None if a is None else a.to(rows.device) for a in t.tensors()]
        ids = None if next_ids is None else next_ids.to(rows.device)
        return transforms.apply(t, rows, next_ids=ids, args=args, lens=self.lens)

    # -- after the forward ---------------------------------------------------------
    def collect(self, chunks, probes, sampled, keep_graph: bool) -> Dict[int, Dict[str, tuple]]:
        """Move this forward's reads into the per-request results: ``chunks[b][name]``
        gets (positions, rows), ``probes[b][name]`` the probe. ``sampled``: the
        tokens sampled from this forward, which deferred next_logprob reads score.
        Returns this forward's live rows: ``{b: {name: (positions, rows)}}``."""
        for cap, rows in self.deferred:
            nxt = cap.next_ids.clone()
            nxt[nxt == SAMPLED] = -1 if sampled is None else int(sampled[cap.req])
            self.out.append((cap, self._transform(cap.read, rows, nxt)))
        live: Dict[int, Dict[str, tuple]] = {}
        for cap, data in self.out:
            if not keep_graph:
                data = data.detach().cpu()
            chunks[cap.req].setdefault(cap.read.name, []).append((cap.positions, data))
            if cap.read.live:
                mine = live.setdefault(cap.req, {})
                if cap.read.name in mine:                    # a second part of one forward
                    p0, d0 = mine[cap.read.name]
                    mine[cap.read.name] = (torch.cat([p0, cap.positions]), torch.cat([d0, data]))
                else:
                    mine[cap.read.name] = (cap.positions, data)
        for cap, probe in self.probes:
            probes[cap.req][cap.read.name] = probe
        self.out, self.deferred, self.probes = [], [], []   # a checkpointed forward outlives this
        return live

    def last_needed_layer(self, n_layers: int) -> Optional[int]:
        """Without generation, the forward can stop after the last layer with work,
        or (``n_layers``) after the final norm: logits reads unembed their own
        rows, so the LM head's pass over the batch never runs."""
        sites = set(self.edits) | set(self.captures)
        if not sites:
            return None
        if any(m in ("final_norm", "logits") for _, m in sites):
            return n_layers
        deepest = max(l for l, _ in sites)
        return n_layers if deepest >= n_layers - 1 else deepest


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def plan(windows, reqs: Sequence[BackendRequest], pads: List[int], prefill: bool,
         feedback: Dict[int, Cell], device, unembed, lens) -> Forward:
    """windows[b] = (first flat row, first absolute position, row count);
    pads[b] = request b's left padding (its first key column); feedback[b]:
    request b's fed-back state, kept across the forwards of one generation."""
    f = Forward(unembed, lens)
    for b, ((row0, pos0, n), r) in enumerate(zip(windows, reqs)):
        if n == 0:
            continue
        keys = computed_limit(len(r.input_ids), r.max_new_tokens)
        for op in r.program.ops:
            if op.kind == "feedback":
                _plan_feedback(f, b, op, row0, pos0, n, feedback, device)
                continue
            off, vidx = op.positions.window(pos0, n)
            if off.numel() == 0:
                continue
            value = op.value
            if value is not None:
                value = value.to(device)
                if op.kind in edits.ROW_VALUED and value.dim() == 2:
                    value = value[vidx.to(device)]
            e = PlannedEdit(op, (off + row0).to(device), value)
            if op.kind == "block":
                e.positions, e.key_offset, e.keys = off + pos0, pads[b], keys
            f.edits.setdefault((op.layer, op.module), []).append(e)
        for rd in r.program.reads:
            off, _ = rd.positions.window(pos0, n)          # in position order
            if off.numel() == 0:
                continue
            nxt = None
            if rd.transform is not None and rd.transform.needs_next_token:
                after = SAMPLED if r.max_new_tokens > 0 else -1
                ids = r.input_ids
                nxt = torch.tensor([ids[p + 1] if prefill and p + 1 < len(ids) else after
                                    for p in (off + pos0).tolist()], dtype=torch.long)
            cap = PlannedRead(b, rd, (off + row0).to(device), off + pos0, nxt)
            if rd.module == "attn_pattern":
                cap.key_offset, cap.keys = pads[b], keys
            f.captures.setdefault((rd.layer, rd.module), []).append(cap)
    return f


def _plan_feedback(f: Forward, b: int, op: WireOp, row0: int, pos0: int, n: int,
                   feedback: Dict[int, Cell], device) -> None:
    """embed[p] = source[p − 1]: the source fills request b's cell in one forward,
    the embed edit of the next reads it (positions inside one forward are cut
    apart by ``segments``)."""
    cell = feedback.setdefault(b, Cell())
    off, _ = op.positions.window(pos0, n)
    if off.numel():
        f.edits.setdefault((0, "embed"), []).append(
            PlannedEdit(WireOp(0, "embed", op.positions, "set"), (off + row0).to(device), None, cell))
    before = op.positions.shift(-1)
    off, _ = before.window(pos0, n)
    if off.numel():
        read = WireRead("", op.source[0], op.source[1], before)
        cap = PlannedRead(b, read, (off + row0).to(device), off + pos0, sink=cell)
        f.captures.setdefault(tuple(op.source), []).append(cap)


def segments(reqs: Sequence[BackendRequest], pads: List[int], T: int) -> List[Tuple[int, int]]:
    """Column spans of the padded prefill. A fed-back position inside the input
    depends on the position before it, so its column runs alone, after it."""
    cuts = {0, T}
    for b, r in enumerate(reqs):
        for op in r.program.ops:
            if op.kind == "feedback":
                for lo, hi, _ in op.positions.segments(0, len(r.input_ids)):
                    for p in range(lo, hi):
                        cuts.update((pads[b] + p, pads[b] + p + 1))
    cuts = sorted(cuts)
    return list(zip(cuts[:-1], cuts[1:]))


def cut(r: BackendRequest) -> bool:
    """Whether a fed-back position lies inside the request's input."""
    return any(op.kind == "feedback" and op.positions.segments(0, len(r.input_ids))
               for op in r.program.ops)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rows(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1])


def _cols(x: torch.Tensor, cols) -> torch.Tensor:
    return x if cols is None else x[:, cols[0]:cols[1]]


def _edit(y: torch.Tensor, e: PlannedEdit) -> None:
    """Apply one op on y, a fresh clone. Rows and values follow y's device:
    layers may live on different GPUs."""
    op = e.op
    if e.cell is not None and e.value is None:  # bound once: a recomputed layer sees the same
        e.value = e.cell.value
    if e.rows.device != y.device:
        e.rows = e.rows.to(y.device)
    if e.value is not None and e.value.device != y.device:   # e.g. a state fed back from a later GPU
        e.value = e.value.to(y.device)
    t = _cols(y, op.cols)
    t[e.rows] = edits.apply(op.kind, t[e.rows], e.value, op.scale)


def _group_key(cap: PlannedRead):
    """Reads that run one transform together. Index arguments match by content
    (each request builds its own), the rest by identity (a shared basis or SAE
    encoder)."""
    t = cap.read.transform
    if cap.sink is not None:
        return None, False, id(cap.sink)
    deferred = cap.next_ids is not None and bool((cap.next_ids == SAMPLED).any())
    args = None if t is None else tuple(
        id(a) if a is None or a.is_floating_point() else (tuple(a.shape), a.cpu().numpy().tobytes())
        for a in t.tensors())
    return cap.read.cols, deferred, None if t is None else (t.signature(), args)
