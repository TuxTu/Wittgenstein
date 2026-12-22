"""
SGLang backend (client side): runs wire programs on an in-process ``sgl.Engine``.

The engine must have the witt plugin installed (the ``sglang.srt.plugins``
entry point of this package), which SGLang loads in every process. Per call:

1. the programs are validated here and written to the shared-memory store as
   one bundle; each instrumented request gets its witt id as its SGLang request
   id (``rid``);
2. the requests go through SGLang's ordinary ``generate`` path, each with a
   unique ``cache_salt`` so its patched KV can never be matched by another
   request (and it never reuses a cached prefix, so every position is computed);
3. captures come back in ``meta_info["witt"]`` — inline when small, as a store
   path when large; live reads' rows also come back while it runs, through the
   store (``serving/client.py``).

A request with an empty program is submitted as an ordinary request: no store
write, CUDA graphs and the prefix cache stay available to it. Next-token
log-probabilities come from SGLang's own ``return_logprob``
(``serving/client.py``).
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Dict, List, Optional, Sequence

from ...core.sites import ModelSpec
from ...ir import Sampling
from ...wire import WireRead
from ..base import BackendError, BackendRequest, BackendResult
from ..serving import client
from ..serving.graph import ENV_GRAPH_SITES
from ..serving.store import ENV_STORE, Store

#: meta_info key of the plugin's manifests (plugin.py).
RESULT_KEY = "witt"


def _sampling(s: Sampling) -> dict:
    """witt's sampling as SGLang's sampling_params."""
    out = {"temperature": s.temperature, "top_p": s.top_p, "top_k": s.top_k if s.top_k > 0 else -1}
    if s.seed is not None:
        out["sampling_seed"] = s.seed
    return out


def _ending(r: BackendRequest) -> dict:
    """Where a generation ends: after its last token, or at one of ``stop``. The
    stop token is returned with the others. (With ``ignore_eos`` SGLang looks
    at no stop token; without it, at its own end-of-sequence ids too.)"""
    return {"ignore_eos": False, "stop_token_ids": list(r.stop), "no_stop_trim": True} if r.stop \
        else {"ignore_eos": True}


class SGLangBackend:
    """``graph_sites``: sites whose add-edits and reads stay inside SGLang's decode
    CUDA graphs, e.g. ``{"resid_post": "all"}`` or ``{"resid_post": [12, 20]}``
    (docs/sglang-integration.md §4). Fixed when the engine starts."""

    #: Engine arguments: the share of GPU memory it takes, quiet logs, and
    #: what lets ``release`` hand GPU memory back.
    MEMORY_ARG = "mem_fraction_static"
    QUIET = {"log_level": "error"}
    MEMORY_SAVER = {"enable_memory_saver": True}

    def __init__(self, model_path: str, *, store: Optional[Store] = None,
                 graph_sites: Optional[Dict[str, object]] = None, **engine_kwargs):
        self.store = store or Store.create()
        # Spawned SGLang processes inherit the environment at launch.
        os.environ[ENV_STORE] = str(self.store.root)
        # Logprobs of sampled tokens under the model, not the tempered distribution
        # sampled from (vLLM's and the torch backend's next_logprob are the same).
        os.environ["SGLANG_RETURN_ORIGINAL_LOGPROB"] = "1"
        if graph_sites:
            os.environ[ENV_GRAPH_SITES] = json.dumps(graph_sites)
        else:
            os.environ.pop(ENV_GRAPH_SITES, None)
        import sglang as sgl
        from transformers import AutoConfig

        self.engine = sgl.Engine(model_path=model_path, **engine_kwargs)
        self.deterministic = bool(engine_kwargs.get("enable_deterministic_inference"))
        cfg = AutoConfig.from_pretrained(
            model_path, trust_remote_code=engine_kwargs.get("trust_remote_code", False))
        self.spec = ModelSpec.from_hf_config(cfg, name=model_path)

    def execute(self, requests: Sequence[BackendRequest], on_rows=None) -> List[BackendResult]:
        if not requests:
            return []
        calls = client.prepare(requests, self.spec)
        kwargs = dict(
            input_ids=[list(r.input_ids) for r in requests],
            sampling_params=[{"max_new_tokens": r.max_new_tokens, **_ending(r),
                              **_sampling(r.sampling)} for r in requests],
        )
        if any(r.sampling.seed is not None for r in requests) and not self.deterministic:
            raise BackendError("a seeded sample on SGLang needs its deterministic mode: "
                               "engine_args={'enable_deterministic_inference': True, "
                               "'sampling_backend': 'pytorch'} (or the torch or vllm engine)")
        if any(calls.logprob_reads):
            kwargs["return_logprob"] = [bool(n) for n in calls.logprob_reads]
            kwargs["logprob_start_len"] = [_logprob_start(r, n)
                                           for r, n in zip(requests, calls.logprob_reads)]
        if any(calls.ids):
            kwargs["rid"] = [wid or f"plain-{uuid.uuid4().hex}" for wid in calls.ids]
            kwargs["cache_salt"] = [wid or "" for wid in calls.ids]
        if calls.programs:      # after every refusal above: nothing is left in the store
            self.store.put_bundle(calls.bundle, calls.programs)   # one file for the whole call
        try:
            with client.live_reader(self.store, calls, on_rows):
                outs = self.engine.generate(**kwargs)
        finally:
            if calls.programs:
                self.store.discard_bundle(calls.bundle)
        if isinstance(outs, dict):
            outs = [outs]
        files: Dict[str, Dict] = {}
        results = []
        for req, wid, out, native in zip(requests, calls.ids, outs, calls.logprob_reads):
            info = out.get("meta_info") or {}
            res = client.result(_manifest(wid, info), list(out.get("output_ids") or []), files,
                                {"sglang": {k: v for k, v in info.items() if k != RESULT_KEY}})
            if native:
                client.answer_logprobs(req, native, _logprob_table(req, native, info), res)
            results.append(res)
        return results

    def release(self, tags: Sequence[str]) -> None:
        """Hand GPU memory back (``kv_cache``, ``weights``) until ``resume``:
        SGLang's memory saver (``enable_memory_saver=True``)."""
        self.engine.release_memory_occupation(list(tags))

    def resume(self, tags: Sequence[str]) -> None:
        self.engine.resume_memory_occupation(list(tags))

    def close(self) -> None:
        try:
            self.engine.shutdown()
        finally:
            self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _manifest(wid: Optional[str], info: Dict) -> Optional[Dict]:
    if wid is None:
        return None
    entries = info.get(RESULT_KEY)
    if not entries:
        raise BackendError(
            "the witt plugin did not run in the SGLang scheduler: install this package "
            "in the SGLang environment so its 'sglang.srt.plugins' entry point is found "
            "(check with: python -c \"import importlib.metadata as m; "
            "print(m.entry_points(group='sglang.srt.plugins'))\")")
    return entries[-1]


# ---------------------------------------------------------------------------
# Next-token log-probabilities through SGLang's own logprobs
# ---------------------------------------------------------------------------

def _logprob_start(req: BackendRequest, reads: List[WireRead]) -> int:
    """Where SGLang's scoring window starts: at the earliest read position itself.
    The window's first token never gets a logprob (no logits precede it in the
    window), so the token after the earliest position must be the second."""
    P = len(req.input_ids)
    first = min(rd.positions.first for rd in reads)
    return max(0, min(first, P - 1))


def _values(entries) -> List[Optional[float]]:
    out = []
    for e in entries or []:
        v = e[0] if isinstance(e, (list, tuple)) else e
        out.append(None if v is None else float(v))
    return out


def _logprob_table(req: BackendRequest, reads: List[WireRead], info: Dict) -> Dict[int, float]:
    """Position p's next-token log-probability is SGLang's logprob of token p+1."""
    P, start = len(req.input_ids), _logprob_start(req, reads)
    table: Dict[int, float] = {}
    for i, v in enumerate(_values(info.get("input_token_logprobs"))):
        if v is not None and start + i - 1 >= 0:      # token start+i, predicted at start+i-1
            table[start + i - 1] = v
    for k, v in enumerate(_values(info.get("output_token_logprobs"))):
        if v is not None:                              # output token k, predicted at P-1+k
            table[P - 1 + k] = v
    return table
