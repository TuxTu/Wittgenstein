"""
The data plane between a client and the engine's worker processes.

Control flows through the engine's normal request path; tensors do not. A client
writes the programs of one call here as a single *bundle* before submitting
(witt ids ``witt-<bundle>.<i>``); a worker loads a bundle once, on first sight
of any of its ids. What the requests read comes back as one file per finishing
step, and some of it while the call runs, in ``events/`` (``Rows``, both): the
rows of live reads (a monitor's), one file per forward, and those of the others
each time there are ``AHEAD`` bytes of them. Everything lives in ``/dev/shm`` by
default, so a hand-off is a memory copy, not disk I/O. A call costs a file for
so many bytes, not one per request, and ``/dev/shm`` never holds much of it.

The client gives a file it has taken back (``free/``), and a worker writes into
it again: its memory is there, and mapped. With a new file each time the hand-over
takes three times as long.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import mmap
import os
import shutil
import uuid
import weakref
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ...packing import pack, raw, unpack
from ...wire import WireProgram, keep_latest, ranges_index

RID_PREFIX = "witt-"
ENV_STORE = "WITT_STORE"
#: What was read goes to the client whenever there are this many bytes of it, while
#: the engine goes on: at the end little is left to hand over.
AHEAD = 16 << 20
#: As many bytes of files are kept to be written again.
KEEP = 256 << 20


def new_bundle() -> str:
    return RID_PREFIX + uuid.uuid4().hex


def bundle_rid(bundle: str, i: int) -> str:
    return f"{bundle}.{i}"


def bundle_of(rid: str) -> str:
    return rid.split(".", 1)[0]


def is_witt_rid(rid: Optional[str]) -> bool:
    return isinstance(rid, str) and rid.startswith(RID_PREFIX)


class Store:
    def __init__(self, root: os.PathLike):
        self.root = Path(root)
        for folder in ("programs", "results", "events", "free"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        #: the files this client has taken and given back, by the end of their names
        self._mapped: Dict[str, mmap.mmap] = {}

    @classmethod
    def create(cls, base: os.PathLike = "/dev/shm") -> "Store":
        """A folder that goes when this process ends, or lets go of the store. One
        that is killed leaves its folder: the next to come here removes it."""
        home = Path(base) / f"witt-{os.environ.get('USER', 'user')}"
        for lock in home.glob("*/alive"):
            with contextlib.suppress(OSError), open(lock) as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)           # refused: its process is there
                shutil.rmtree(lock.parent, ignore_errors=True)
        store, pid = cls(home / uuid.uuid4().hex[:12]), os.getpid()
        store._alive = open(store.root / "starting", "w")
        fcntl.flock(store._alive, fcntl.LOCK_EX)
        os.rename(store.root / "starting", store.root / "alive")        # there only when it is locked
        weakref.finalize(store, lambda root: os.getpid() == pid and shutil.rmtree(root, ignore_errors=True), store.root)
        return store

    @classmethod
    def from_env(cls) -> Optional["Store"]:
        root = os.environ.get(ENV_STORE)
        return cls(root) if root else None

    # -- programs: client -> scheduler -------------------------------------
    def put_bundle(self, bundle: str, programs: Dict[str, WireProgram]) -> None:
        payload = pack({rid: p.to_payload() for rid, p in programs.items()})
        _atomic_write(self.root / "programs" / f"{bundle}.bundle", payload)

    def take_bundle(self, bundle: str, unlink: bool = True) -> Optional[Dict[str, WireProgram]]:
        """Read a bundle. Under tensor parallelism every rank reads it, so they
        leave it (unlink=False) and the client removes it after the call."""
        path = self.root / "programs" / f"{bundle}.bundle"
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        if unlink:
            path.unlink(missing_ok=True)
        return {rid: WireProgram.from_payload(p) for rid, p in unpack(data).items()}

    def discard_bundle(self, bundle: str) -> None:
        (self.root / "programs" / f"{bundle}.bundle").unlink(missing_ok=True)

    # -- rows: workers -> client ------------------------------------------------
    def put_results(self, name: str, rows: "Rows") -> str:
        """What the requests that finished in one step read."""
        return self._put("results", name, rows)

    def put_events(self, name: str, rows: "Rows") -> str:
        """What was read so far, while the call runs."""
        return self._put("events", name, rows)

    def _put(self, folder: str, name: str, rows: "Rows") -> str:
        parts = rows.laid_out()
        at = self._to_write(sum(len(part) for _, part in parts))
        with open(at, "r+b") as f:
            for start, part in parts:
                f.seek(start)
                f.write(part)
        path = self.root / folder / f"{name}.{at.name}"
        os.rename(at, path)
        return str(path)

    def _to_write(self, size: int) -> Path:
        """A file for ``size`` bytes, in no one else's hands: of those given back
        the smallest that holds them, else the largest, else a new one."""
        free, taken_by_another = {}, contextlib.suppress(FileNotFoundError)
        for entry in os.scandir(self.root / "free"):
            with taken_by_another:
                free[entry.name] = entry.stat().st_size
        for name in sorted(free, key=lambda name: (free[name] < size, abs(free[name] - size))):
            with taken_by_another:
                os.rename(self.root / "free" / name, self.root / name)
                return self.root / name
        path = self.root / uuid.uuid4().hex
        path.touch()
        return path

    def event_files(self) -> List[str]:
        """The files of ``put_events``, oldest first per writing process."""
        try:
            names = sorted(os.listdir(self.root / "events"))
        except FileNotFoundError:
            return []
        return [str(self.root / "events" / n) for n in names]

    def take(self, path: str) -> "Taken":
        """A file's rows, {witt id: {read name: (positions, rows)}} as in
        ``WireResult``. The file is there no more. Every read has memory of its
        own: one that is kept does not hold the others."""
        own, size = path.rsplit(".", 1)[1], os.path.getsize(path)
        memory = self._mapped.pop(own, None)
        if memory is None or len(memory) < size:
            with open(path, "r+b") as f:
                memory = mmap.mmap(f.fileno(), size, flags=mmap.MAP_SHARED | mmap.MAP_POPULATE)
        rows = Rows.read(memory)
        if size + sum(map(len, self._mapped.values())) <= KEEP:
            self._mapped[own] = memory
            os.rename(path, self.root / "free" / own)
        else:
            os.unlink(path)
        return rows

    def close(self) -> None:
        self._mapped.clear()
        shutil.rmtree(self.root, ignore_errors=True)


#: What a file held: {witt id: {read name: (positions, rows)}}.
Taken = Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]


class Rows:
    """What requests read, on its way to the client: the tensors its rows are in,
    as they left the GPU, each once, and for every read which rows are its own.
    (A tensor for each read costs more than the forward of a small model.)

    A *block* is the tensor of one forward, or those of decode steps with the
    same reads, one step after another: (steps, rows, width).

    In a file: the length of the header, the header (JSON: the index, and each
    block's dtype and shape), then the blocks' bytes, straight from their memory."""

    def __init__(self) -> None:
        self.blocks: List[Sequence[torch.Tensor]] = []
        #: witt id -> a read (its name, whether it is of several layers) -> its pieces, as
        #: they were computed one after another: [block, first row at each layer, position ranges]
        self.index: Dict[str, Dict[Tuple[str, bool], List[list]]] = {}
        self._numbers: Dict[int, int] = {}

    def add(self, rid: str, read: Tuple[str, bool], ranges: List[Tuple[int, int]],
            block: Sequence[torch.Tensor], firsts: List[int]) -> None:
        """``ranges``: positions, ascending. Of the read's layer ``i`` they have the
        rows of ``block`` from ``firsts[i]`` on; in a block of several steps,
        row ``firsts[i]`` of one step after another."""
        n = self._numbers.setdefault(id(block[0]), len(self.blocks))
        if n == len(self.blocks):
            self.blocks.append(block)
        self.index.setdefault(rid, {}).setdefault(read, []).append([n, firsts, ranges])

    def laid_out(self) -> List[Tuple[int, memoryview]]:
        """The file, in parts: where each begins, and its bytes."""
        self._cut_down()
        said: Dict[Tuple[str, bool], int] = {}         # many requests read the same: said once
        index = {rid: [[said.setdefault(k, len(said)), pieces] for k, pieces in reads.items()]
                 for rid, reads in self.index.items()}
        head = json.dumps({"reads": list(said), "index": index,
                           "blocks": [[str(b[0].dtype)[6:], [len(b), *b[0].shape]] for b in self.blocks]}).encode()
        parts = [(0, memoryview(len(head).to_bytes(8, "little") + head))]
        for block, at in zip(self.blocks, _places(8 + len(head), [len(b) * b[0].nbytes for b in self.blocks])):
            parts += ((at + i * t.nbytes, raw(t)) for i, t in enumerate(block) if t.nbytes)
        return parts

    def _cut_down(self) -> None:
        """Leave out what belongs to nobody here, where it is the larger part of
        a block: rows of requests that still run."""
        pieces: List[List[list]] = [[] for _ in self.blocks]
        for reads in self.index.values():
            for of_read in reads.values():
                for piece in of_read:
                    pieces[piece[0]].append(piece)
        for n, (block, mine) in enumerate(zip(self.blocks, pieces)):
            sizes = [_count(ranges) if len(block) == 1 else 1 for _, _, ranges in mine]      # rows a layer, of a step
            runs = [(first, first + k) for (_, firsts, _), k in zip(mine, sizes) for first in firsts]
            if 2 * _count(runs) < len(block[0]):
                rows, at = ranges_index(runs), 0
                self.blocks[n] = [t.index_select(0, rows) for t in block]
                for piece, k in zip(mine, sizes):
                    layers = len(piece[1])
                    piece[1] = [at + i * k for i in range(layers)]
                    at += layers * k

    @staticmethod
    def read(memory: mmap.mmap) -> Taken:
        """The rows of a file, in memory of their own."""
        n = 8 + int.from_bytes(memory[:8], "little")
        head = json.loads(memory[8:n])
        kinds = [(getattr(torch, dtype), shape, math.prod(shape)) for dtype, shape in head["blocks"]]
        blocks = [torch.frombuffer(memory, dtype=dtype, count=numbers, offset=at).view(shape) if numbers
                  else torch.empty(shape, dtype=dtype)
                  for (dtype, shape, numbers), at in zip(kinds, _places(n, [k * d.itemsize for d, _, k in kinds]))]
        return {rid: {head["reads"][n][0]: joined(pieces, blocks, head["reads"][n][1]) for n, pieces in reads}
                for rid, reads in head["index"].items()}


def joined(pieces: Sequence[Sequence], blocks: Sequence[torch.Tensor],
           several: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """A read from its pieces (``Rows.index``): its positions, ascending, and a
    row for each, in memory of its own; of a read of several layers, (layers,
    positions, width). A position computed again (a request that was preempted
    starts over) keeps its latest row."""
    if not pieces:
        return torch.empty(0, dtype=torch.int64), torch.empty(0)
    ranges = [r for _, _, of_piece in pieces for r in of_piece]
    positions = _run(*ranges[0]) if len(ranges) == 1 else ranges_index(ranges)
    parts = [_piece(blocks[n], firsts, _count(of_piece)) for n, firsts, of_piece in pieces]
    if len(parts) > 1:
        rows = torch.cat(parts, dim=1)
    else:
        rows = parts[0].clone() if len(pieces[0][1]) == 1 else parts[0]        # of one layer: a view
    if not several:
        rows = rows[0]
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):     # not a prefill, then decode steps
        positions, rows = keep_latest(positions, rows)
    return positions, rows


def _piece(block: torch.Tensor, firsts: Sequence[int], n: int) -> torch.Tensor:
    """One piece of a read (``Rows.add``), (layers, n, width): of one layer a
    view of the block, else a copy."""
    steps, per_step, *width = block.shape
    if len(firsts) == 1:
        first = firsts[0]
        return block[:, first:first + n] if steps == 1 else block[None, :n, first]
    index = torch.tensor(firsts)
    if n > 1:
        index = (index[:, None] + torch.arange(n) * (1 if steps == 1 else per_step)).flatten()
    return block.flatten(0, 1).index_select(0, index).view(len(firsts), n, *width)


@lru_cache(maxsize=64)
def _run(first: int, end: int) -> torch.Tensor:
    """These positions, one tensor for all the reads that have them."""
    return torch.arange(first, end)


def _count(ranges: Sequence[Sequence[int]]) -> int:
    return sum(b - a for a, b in ranges)


def _places(at: int, sizes: Sequence[int]) -> List[int]:
    """Where in a file tensors of these sizes begin, after byte ``at``: at
    multiples of 64, as in memory."""
    out = []
    for size in sizes:
        out.append((at + 63) // 64 * 64)
        at = out[-1] + size
    return out


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
