"""
vLLM backend (client side): runs wire programs on an in-process ``vllm.LLM``.

Nothing is installed into vLLM ahead of time: the engine starts with
``worker_extension_cls`` set to ``plugin.WorkerExtension``, and one collective
RPC (``witt_install``) wraps every worker's model runner (vLLM's V2 runner, its
default). Per call:

1. the programs are validated here and written to the shared-memory store as
   one bundle;
2. the requests go through vLLM's ordinary ``generate``; an instrumented one
   carries its witt id in ``SamplingParams.extra_args`` and as its
   ``cache_salt``, so its patched KV can never be matched by another request
   (and it never reuses a cached prefix, so every position is computed);
3. after ``generate`` returns, one collective RPC (``witt_take``) collects
   the manifests: captures inline when small, else a store path; live reads'
   rows also come back while it runs, through the store (``serving/client.py``).

A request with an empty program is submitted as an ordinary request, and only
steps that schedule an instrumented request leave vLLM's compiled, CUDA-graphed
path. Next-token log-probabilities come from vLLM's own logprobs
(``serving/client.py``).
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

from ...core.sites import ModelSpec
from ...ir import Sampling
from ...wire import computed_limit
from ..base import BackendError, BackendRequest, BackendResult
from ..serving import client
from ..serving.graph import ENV_GRAPH_SITES
from ..serving.store import ENV_STORE, Store
from . import plugin


def _sampling(s: Sampling) -> dict:
    """witt's sampling as vLLM's SamplingParams fields."""
    return dict(temperature=s.temperature, top_p=s.top_p, top_k=max(s.top_k, 0), seed=s.seed)


class VLLMBackend:
    #: Engine arguments: the share of GPU memory it takes, quiet logs, and
    #: what lets ``release`` hand GPU memory back.
    MEMORY_ARG = "gpu_memory_utilization"
    QUIET = {"disable_log_stats": True}
    MEMORY_SAVER = {"enable_sleep_mode": True}

    def __init__(self, model_path: str, *, store: Optional[Store] = None,
                 graph_sites: Optional[Dict[str, object]] = None, **engine_kwargs):
        """``graph_sites``: sites whose add-edits and reads stay inside vLLM's
        decode CUDA graphs (``serving/graph.py``). The hooks must be in the
        captured forward, so the model is not torch.compile'd: the default
        compilation_config becomes {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
        (clean decode about 10% slower than compiled; steered decode no longer
        leaves its graphs)."""
        self.store = store or Store.create()
        # vLLM's engine-core and worker processes inherit the environment at launch.
        os.environ[ENV_STORE] = str(self.store.root)
        if graph_sites:
            os.environ[ENV_GRAPH_SITES] = json.dumps(graph_sites)
            engine_kwargs.setdefault("compilation_config",
                                     {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
        else:
            os.environ.pop(ENV_GRAPH_SITES, None)
        # Spawned, never forked: a fork after this process touched CUDA (which
        # vLLM cannot always detect) fails in the child. As with SGLang, a
        # script's top-level code then belongs under `if __name__ == "__main__"`.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from transformers import AutoConfig
        from vllm import LLM

        # Hybrid models' recurrent state (linear attention, Mamba) in fp32: vLLM
        # keeps it in the model dtype by default, and a bf16 state drifts over
        # decode steps (seen: 1.5 nats on one token of Qwen3-Next against the
        # fp32 reference). No effect on other models.
        engine_kwargs.setdefault("mamba_ssm_cache_dtype", "float32")
        self.llm = LLM(model=model_path, worker_extension_cls=plugin.EXTENSION, **engine_kwargs)
        cfg = AutoConfig.from_pretrained(
            model_path, trust_remote_code=engine_kwargs.get("trust_remote_code", False))
        self.spec = ModelSpec.from_hf_config(cfg, name=model_path)
        problems = [s for s in self.llm.collective_rpc("witt_install") if s != "ok"]
        if problems:
            self.close()
            raise BackendError(f"cannot instrument this vLLM engine: {problems[0]}")

    def execute(self, requests: Sequence[BackendRequest], on_rows=None) -> List[BackendResult]:
        if not requests:
            return []
        from vllm import SamplingParams

        calls = client.prepare(requests, self.spec)
        prompts, params = [], []
        for r, wid, native in zip(requests, calls.ids, calls.logprob_reads):
            prompt = {"prompt_token_ids": list(r.input_ids)}
            if wid is not None:
                prompt["cache_salt"] = wid
            prompts.append(prompt)
            params.append(SamplingParams(
                max_tokens=max(r.max_new_tokens, 1),       # vLLM samples at least one token
                **_sampling(r.sampling), ignore_eos=True, detokenize=False,
                stop_token_ids=list(r.stop) or None,
                logprobs=0 if native else None, prompt_logprobs=0 if native else None,
                extra_args=None if wid is None else {plugin.KEY: wid}))
        if calls.programs:
            self.store.put_bundle(calls.bundle, calls.programs)   # one file for the whole call
        try:
            with client.live_reader(self.store, calls, on_rows):
                outs = self.llm.generate(prompts, params, use_tqdm=False)
                manifests = self._take(requests, calls.ids, outs) if calls.programs else {}
        finally:
            if calls.programs:
                self.store.discard_bundle(calls.bundle)
        files: Dict[str, Dict] = {}
        results = []
        for req, wid, out, native in zip(requests, calls.ids, outs, calls.logprob_reads):
            output_ids = list(out.outputs[0].token_ids)[:req.max_new_tokens]
            res = client.result(manifests.get(wid), output_ids, files,
                                {"vllm": {"cached_tokens": out.num_cached_tokens or 0}})
            if native:
                client.answer_logprobs(req, native, _logprob_table(req, out), res)
            results.append(res)
        return results

    def _take(self, requests, ids, outs) -> Dict[str, Dict]:
        """Every worker's manifests for this call's instrumented requests. Rank 0
        returns the captures; another rank's error, if any, wins."""
        done = [(wid, computed_limit(len(r.input_ids),
                                     min(r.max_new_tokens, len(out.outputs[0].token_ids))))
                for r, wid, out in zip(requests, ids, outs) if wid is not None]
        per_rank = self.llm.collective_rpc("witt_take", args=(done,))
        manifests = {m["rid"]: m for m in per_rank[0]}
        for ms in per_rank[1:]:
            for m in ms:
                if m.get("error") and not manifests[m["rid"]].get("error"):
                    manifests[m["rid"]]["error"] = m["error"]
        return manifests

    def release(self, tags: Sequence[str]) -> None:
        """Hand GPU memory back until ``resume``: vLLM's sleep mode
        (``enable_sleep_mode=True``), which discards the KV cache and offloads
        the weights whatever ``tags`` asks."""
        self.llm.sleep(level=1)

    def resume(self, tags: Sequence[str]) -> None:
        self.llm.wake_up()

    def close(self) -> None:
        try:
            self.llm.llm_engine.engine_core.shutdown()
        finally:
            self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _logprob_table(req: BackendRequest, out) -> Dict[int, float]:
    """Position p's next-token log-probability: vLLM's prompt logprob of input
    token p+1, or its logprob of the output token sampled at p (only the
    ``max_new_tokens`` requested: a prefill-only request samples one anyway)."""
    table: Dict[int, float] = {}
    ids, P = req.input_ids, len(req.input_ids)
    for i, entry in enumerate(out.prompt_logprobs or []):
        lp = None if entry is None or i == 0 else entry.get(ids[i])
        if lp is not None:
            table[i - 1] = float(lp.logprob)
    sample = out.outputs[0]
    for k, (tok, entry) in enumerate(zip(sample.token_ids, sample.logprobs or [])):
        lp = entry.get(tok) if k < req.max_new_tokens else None
        if lp is not None:
            table[P - 1 + k] = float(lp.logprob)
    return table
