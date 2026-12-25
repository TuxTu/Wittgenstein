"""
The client half of a serving-engine backend: what every engine's client does
the same way around submitting its requests.

    calls = prepare(requests, spec)   # validate; split off next-token logprobs; bundle
    store.put_bundle(calls.bundle, calls.programs)
    with Arrivals(store, calls, on_rows) as back:    # takes what comes while the engine runs
        ...submit request i with its witt id calls.ids[i] (None: an ordinary request), and wait...
    back.result(manifest, output_ids, meta)          # the runtime's manifest -> BackendResult
    answer_logprobs(request, reads, table, result)   # the engine's own logprobs -> reads

Next-token log-probabilities (``next_logprob`` reads of ``logits``) are not sent
to the runtime: the engine computes them itself on the device, from the same
(edited) hidden states, and returns one number per token. A program made only
of such reads stays an ordinary request.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ...core.sites import ModelSpec
from ...wire import TOKENS, WireProgram, WireRead, WireResult, computed_limit, keep_latest, validate
from ..base import BackendError, BackendRequest, BackendResult
from .store import AHEAD, Store, bundle_rid, new_bundle


@dataclass
class Prepared:
    requests: Sequence[BackendRequest]
    bundle: str
    programs: Dict[str, WireProgram]       # witt id -> what the runtime runs
    ids: List[Optional[str]]               # per request: its witt id, None if ordinary
    logprob_reads: List[List[WireRead]]    # per request: reads the engine's logprobs answer
    comes_early: bool                      # rows may come while the engine runs


def prepare(requests: Sequence[BackendRequest], spec: ModelSpec) -> Prepared:
    bundle, programs, ids, native = new_bundle(), {}, [], []
    live, numbers = False, 0
    for i, r in enumerate(requests):
        validate(r.program, spec)
        own = [rd for rd in r.program.reads if is_next_logprob(rd)]
        program = WireProgram(ops=r.program.ops, spec=r.program.spec,
                              reads=[rd for rd in r.program.reads if not is_next_logprob(rd)],
                              output=bool(r.max_new_tokens or own))
        native.append(own)
        if program.ops or program.reads:
            wid = bundle_rid(bundle, i)
            programs[wid] = program
            ids.append(wid)
            limit = computed_limit(len(r.input_ids), r.max_new_tokens)
            for rd in program.reads:
                width = spec.width(rd.module, rd.cols) or 0
                if rd.transform is not None:
                    width = rd.transform.width(width, spec.vocab_size)
                layers = 1 if isinstance(rd.layer, int) else len(rd.layer)
                numbers += layers * (rd.positions.count or limit) * width
                live = live or rd.live
        else:
            ids.append(None)
    return Prepared(requests, bundle, programs, ids, native, live or 2 * numbers >= AHEAD)


class Arrivals:
    """What the workers send back of one call. Some rows come while the engine
    runs: a thread takes their files as they appear, hands the live ones to
    ``on_rows(request index, rows)``, and puts every row where it belongs in the
    result; on exit, the calling thread takes what is left, and re-raises the
    first error ``on_rows`` raised (later rows of the call are then not handed
    over: the engine cannot be stopped mid-call)."""

    POLL_S = 0.001

    def __init__(self, store: Store, calls: Prepared, on_rows: Optional[Callable] = None) -> None:
        self.store, self.calls, self.on_rows = store, calls, on_rows
        self.error: Optional[BaseException] = None
        self._index = {wid: i for i, wid in enumerate(calls.ids) if wid is not None}
        self._early: Dict[str, Dict[str, _Growing]] = {}
        self._files: Dict[str, Dict] = {}                # the store's result files, each read once
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="witt-arrivals", daemon=True) \
            if calls.comes_early else None

    def __enter__(self) -> "Arrivals":
        if self._thread is not None:
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self.calls.programs:
            self.poll()
        if self.error is not None and exc[0] is None:
            raise self.error

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self.poll():
                self._stop.wait(self.POLL_S)

    def poll(self) -> int:
        files = self.store.event_files()
        for path in files:
            for rid, rows in self.store.take(path).items():
                if rid not in self._index or self.error is not None:
                    continue
                try:
                    self._take(rid, rows)
                except BaseException as e:  # noqa: BLE001 — re-raised on exit
                    self.error = e
        return len(files)

    def _take(self, rid: str, rows: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> None:
        i = self._index[rid]
        r, mine, live = self.calls.requests[i], self._early.setdefault(rid, {}), {}
        for rd in self.calls.programs[rid].reads:
            if rd.name in rows:
                if rd.name not in mine:
                    limit = computed_limit(len(r.input_ids), r.max_new_tokens)
                    mine[rd.name] = _Growing(rd.positions.window(0, limit)[0])
                mine[rd.name].put(*rows[rd.name])
                if rd.live:
                    live[rd.name] = rows[rd.name]
        if self.on_rows is not None and (live or TOKENS in rows):
            if TOKENS in rows:
                live[TOKENS] = (rows[TOKENS][0], rows[TOKENS][1].long())       # the engine's may be int32
            self.on_rows(i, live)

    def result(self, manifest: Optional[Dict[str, Any]], output_ids: List[int], meta: Dict[str, Any]) -> BackendResult:
        """A request's result from its runtime manifest (None: an ordinary request)."""
        if manifest is None:
            return BackendResult(output_ids=output_ids, result=WireResult(), meta=meta)
        rid = manifest["rid"]
        if manifest.get("error"):
            raise BackendError(f"request {rid} failed in the engine: {manifest['error']}")
        path, reads = manifest.get("path"), {}
        if path is not None:
            if path not in self._files:
                self._files[path] = self.store.take(path)
            reads = self._files[path].pop(rid)
        for name, early in self._early.pop(rid, {}).items():
            early.put(*reads[name])
            reads[name] = early.before(manifest["computed"]) or reads[name]
        return BackendResult(output_ids=output_ids, result=WireResult(reads=reads), meta={**manifest, **meta})


class _Growing:
    """A read whose rows come in parts. Each row has its place from the start;
    parts go there once they are ``TOGETHER`` bytes (a monitor's are one row)."""

    TOGETHER = 1 << 18

    def __init__(self, positions: torch.Tensor):
        self.positions = positions                       # all it can have, ascending
        self.there = torch.zeros(positions.numel(), dtype=torch.bool)
        self.rows: Optional[torch.Tensor] = None
        self._parts: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._bytes = 0

    def put(self, positions: torch.Tensor, rows: torch.Tensor) -> None:
        if positions.numel():
            self._parts.append((positions, rows))
            self._bytes += rows.nbytes
            if self._bytes >= self.TOGETHER:
                self._place()

    def _place(self) -> None:
        positions, rows = self._parts[0]
        if len(self._parts) > 1:
            positions = torch.cat([p for p, _ in self._parts])
            rows = torch.cat([r for _, r in self._parts], dim=-2)
        self._parts, self._bytes = [], 0
        if bool((positions[1:] <= positions[:-1]).any()):               # computed again after it was preempted
            positions, rows = keep_latest(positions, rows)
        # The engine may have computed a step too many.
        n = int((positions <= self.positions[-1]).sum()) if self.positions.numel() else 0
        if n == 0:
            return
        if self.rows is None:
            self.rows = rows.new_empty((*rows.shape[:-2], self.positions.numel(), rows.shape[-1]))
        at = torch.searchsorted(self.positions, positions[:n])
        self.rows.index_copy_(-2, at, rows[..., :n, :])
        self.there[at] = True

    def before(self, limit: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Positions and rows, of a run that computed the positions before ``limit``."""
        if self._parts:
            self._place()
        if self.rows is None:
            return None
        there = self.there & (self.positions < limit)
        if there.all():
            return self.positions, self.rows
        there = there.nonzero().flatten()
        return self.positions[there], self.rows.index_select(-2, there)


def is_next_logprob(rd: WireRead) -> bool:
    return (rd.module == "logits" and rd.transform is not None
            and rd.transform.kind == "next_logprob" and rd.cols is None and not rd.grad)


def answer_logprobs(req: BackendRequest, reads: List[WireRead], table: Dict[int, float],
                    res: BackendResult) -> None:
    """Fill next_logprob reads from ``table``: position -> log-probability of the
    token after it (an input token's within the prompt, an output token's after)."""
    limit = computed_limit(len(req.input_ids), len(res.output_ids))
    for rd in reads:
        pos, _ = rd.positions.window(0, limit)          # the positions computed, ascending
        vals = torch.tensor([table.get(int(p), float("nan")) for p in pos], dtype=torch.float32)
        res.result.reads[rd.name] = (pos, vals[:, None])
