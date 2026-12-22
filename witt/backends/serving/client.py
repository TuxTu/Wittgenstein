"""
The client half of a serving-engine backend: what every engine's client does
the same way around submitting its requests.

    calls = prepare(requests, spec)   # validate; split off next-token logprobs; bundle
    store.put_bundle(calls.bundle, calls.programs)
    ...submit request i with its witt id calls.ids[i] (None: an ordinary request)...
    result(manifest, output_ids, files, meta)        # the runtime's manifest -> BackendResult
    answer_logprobs(request, reads, table, result)   # the engine's own logprobs -> reads

Live reads: ``with live_reader(store, calls, on_rows): ...submit and wait...``
hands each forward's rows to ``on_rows`` while the engine runs (a thread that
takes the workers' event files as they appear), and the rest on exit.

Next-token log-probabilities (``next_logprob`` reads of ``logits``) are not sent
to the runtime: the engine computes them itself on the device, from the same
(edited) hidden states, and returns one number per token. A program made only
of such reads stays an ordinary request.
"""
from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from ...core.sites import ModelSpec
from ...wire import TOKENS, WireProgram, WireRead, WireResult, computed_limit, ranges_index, validate
from ..base import BackendError, BackendRequest, BackendResult
from .store import Store, bundle_rid, from_inline, new_bundle


@dataclass
class Prepared:
    bundle: str
    programs: Dict[str, WireProgram]       # witt id -> what the runtime runs
    ids: List[Optional[str]]               # per request: its witt id, None if ordinary
    logprob_reads: List[List[WireRead]]    # per request: reads the engine's logprobs answer


def prepare(requests: Sequence[BackendRequest], spec: ModelSpec) -> Prepared:
    bundle, programs, ids, native = new_bundle(), {}, [], []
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
        else:
            ids.append(None)
    return Prepared(bundle, programs, ids, native)


def result(manifest: Optional[Dict[str, Any]], output_ids: List[int],
           files: Dict[str, Dict], meta: Dict[str, Any]) -> BackendResult:
    """A request's result from its runtime manifest (None: an ordinary request).
    ``files`` caches the store's result files, each read once per call."""
    if manifest is None:
        return BackendResult(output_ids=output_ids, result=WireResult(), meta=meta)
    rid = manifest["rid"]
    if manifest.get("error"):
        raise BackendError(f"request {rid} failed in the engine: {manifest['error']}")
    reads = manifest.get("reads")
    if reads is not None:
        reads = {k: (from_inline(p), from_inline(d)) for k, (p, d) in reads.items()}
    elif manifest.get("path"):
        path = manifest["path"]
        if path not in files:
            files[path] = Store.take_results(path)
        reads = files[path].get(rid)
    meta = {**{k: v for k, v in manifest.items() if k != "reads"}, **meta}
    return BackendResult(output_ids=output_ids, result=WireResult(reads=dict(reads or {})), meta=meta)


class LiveReader:
    """Hands the workers' live rows to ``on_rows(request index, rows)`` as their
    files appear, from a thread; on exit, takes what is left in the calling
    thread and re-raises the first error ``on_rows`` raised (later rows of the
    call are then dropped: the engine cannot be stopped mid-call)."""

    POLL_S = 0.001

    def __init__(self, store: Store, ids: Sequence[Optional[str]], on_rows: Callable) -> None:
        self.store, self.on_rows = store, on_rows
        self.index = {wid: i for i, wid in enumerate(ids) if wid is not None}
        self.error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="witt-live-reader", daemon=True)

    def __enter__(self) -> "LiveReader":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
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
            for rid, rows in _unpack_events(*Store.take_events(path)).items():
                i = self.index.get(rid)
                if i is None or self.error is not None:
                    continue
                try:
                    self.on_rows(i, rows)
                except BaseException as e:  # noqa: BLE001 — re-raised on exit
                    self.error = e
        return len(files)


def _unpack_events(header, tensors) -> Dict[str, Dict[str, Any]]:
    """An events file as rows by request: {rid: {name: (positions, rows), TOKENS: ...}},
    each request's forwards concatenated in order."""
    parts: Dict[str, Dict[str, List]] = {}
    for rid, name, g, at, n, ranges in header["entries"]:
        parts.setdefault(rid, {}).setdefault(name, []).append(
            (ranges_index([tuple(r) for r in ranges]), tensors[g][at:at + n]))
    tokens = tensors[-1]
    for rid, at, p0, n in header["tokens"]:
        parts.setdefault(rid, {}).setdefault(TOKENS, []).append(
            (torch.arange(p0, p0 + n), tokens[at:at + n]))
    return {rid: {k: (torch.cat([p for p, _ in v]), torch.cat([d for _, d in v])) if len(v) > 1 else v[0]
                  for k, v in reads.items()}
            for rid, reads in parts.items()}


def live_reader(store: Store, calls: Prepared, on_rows: Optional[Callable]):
    """A LiveReader when this call has live reads and someone takes their rows."""
    if on_rows is None or not any(rd.live for p in calls.programs.values() for rd in p.reads):
        return contextlib.nullcontext()
    return LiveReader(store, calls.ids, on_rows)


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
