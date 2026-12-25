# How vLLM is instrumented

Target: **vLLM 0.32.0** (released 2026-10-18), its default **V2 model runner**.
Nothing is installed into vLLM and no vLLM source is edited. The backend
starts vLLM with a *worker extension*, vLLM's own way to add collective-RPC
methods to its workers, and wraps four names of the model runner from there.

Everything that does not depend on the engine is shared with the SGLang backend
(`witt/backends/serving/`, see `framework-design.md` §5): the in-engine runtime,
its batched kernels, the shared-memory store, the module hooks and the client's
bundling. The vLLM adapter is `witt/backends/vllm/` (two files, ~330 lines; the SGLang
adapter is ~540, the shared layer ~1,560).

## 1. Mechanism: a worker extension

```python
LLM(model=..., worker_extension_cls="witt.backends.vllm.plugin.WorkerExtension")
```

vLLM mixes `WorkerExtension` into its worker class in every worker process
(one per tensor-parallel rank). It adds two methods, which the client calls with
`LLM.collective_rpc` by name, so no callable is ever pickled:

| RPC | when | what |
|---|---|---|
| `witt_install` | once, after the engine starts | wraps this worker's model runner (below) |
| `witt_take` | once per call, after `generate` returns | writes the call's captures to the store; returns manifests |

`witt_install` wraps (`vllm.v1.worker.gpu.model_runner`):

| wrapped | role |
|---|---|
| `GPUModelRunner.execute_model` | a step that schedules a witt request runs instrumented: per-forward context open and closed, captures moved to host after the forward |
| `GPUModelRunner.prepare_inputs` | the step's `InputBatch` gives the layout: request *i* is rows `query_start_loc[i]…` at positions `num_computed_tokens[i]…` |
| `dispatch_cg_and_sync_dp` | `need_eager=True` for such a step: no CUDA graph |
| `set_forward_context` | `skip_compiled=True` for such a step: the model's Python `forward`, not its `torch.compile`d graph |

The last two are arguments vLLM already has (eager profiling runs and
encoder-decoder steps use them). Every other site is reached through PyTorch
hooks on module instances (`serving/hooks.py`), installed at the first
instrumented step, from the architecture table `witt/core/arch.py` (§2).

A step without witt requests is untouched: compiled, CUDA-graphed, and the
module hooks never run, because the compiled graph was traced before they
existed (vLLM compiles once, with Dynamo's guards dropped).

## 2. Where each site lives in vLLM's forward

vLLM's decoder layers come in two shapes. Both are shared with SGLang (whose
model code vLLM's descends from), so the same hooks serve both engines.

**Fused add+norm** (Llama, Qwen 2/3, Mistral, Mixtral, Qwen MoE, DeepSeek-V2,
gpt-oss, Gemma 1–3, Qwen3-Next): `h, residual = norm(h, residual)` before
attention and before the MLP, and `model.norm(h, residual)` at the end. The
stream is `h + residual`; `h` is the component joining it. Edits change `h` and
`residual` in place before the call (a `set` writes the target into `h` and
zeros `residual`, so the kernel's fp32 add yields the target exactly); reads
take the stream from the call's second output. Layer 0's call has no residual:
its input is the embedding.

| stream site | call |
|---|---|
| `embed` | layer 0 `input_layernorm(h)` |
| `resid_post[l−1]`, `mlp_out[l−1]` | layer *l* `input_layernorm(h, residual)` |
| `resid_mid[l]`, `attn_out[l]` | `post_attention_layernorm` (Gemma 2/3: `pre_feedforward_layernorm`) |
| `resid_post[L−1]`, `final_norm`, `logits` | `model.norm(h, residual)` |

**Explicit residual adds** (GPT-2; OLMo 2, which vLLM runs through its
Transformers backend): the transformers module tree, reached as on the torch
backend. vLLM's Transformers backend carries a leading batch dimension of one,
which the hooks drop.

**Inner sites**: `attn_z` is the input of `o_proj`, `mlp_act` the input of
`down_proj`, `router_logits` the output of the MoE gate (`mlp.gate`,
`block_sparse_moe.gate`, gpt-oss's `mlp.router`); the experts route on that
tensor, so an edit to it reroutes.

`logits` reads run only the read rows through the LM head (and the model's
final soft-capping), from the final norm's output.

## 3. Request lifecycle

1. The client validates every program, writes them to `/dev/shm` as one
   bundle, and gives each instrumented request its witt id in
   `SamplingParams.extra_args["witt"]` and as its `cache_salt` (no other
   request can match its patched KV; it reuses no cached prefix, so every
   position is computed).
2. `execute_model` notes the step's new witt requests (from
   `scheduled_new_reqs`); if the step schedules any, it runs eagerly and
   uncompiled, and `prepare_inputs` plans it (`Runtime.begin_forward`): one
   plan per forward, in plain integers, grouped across requests.
3. The hooks apply edits and gather reads; after the forward, all of its reads
   leave the GPU in one copy to pinned memory, with one event.
4. After `generate` returns, `witt_take` writes one store file for the call: the
   tensors as they left the GPU, and whose rows are where. The client cuts out
   each read. Under tensor parallelism rank 0 returns the captures, and any
   rank's error fails the request.

Live reads (a monitor's), and others when there is much of them, leave while
the engine runs, as on SGLang (`docs/sglang-integration.md` §3): a thread in the
worker process writes them to the store once their copy is done, and
`witt_take` waits for those writes, so they reach the client before the results.
For a live read the runtime also takes the forward's `InputBatch.input_ids` rows,
in `prepare_inputs`.

Next-token log-probabilities are vLLM's own (`logprobs=0`,
`prompt_logprobs=0`; vLLM's default `raw_logprobs`, before temperature), from
the same edited hidden states. A program made only of them stays an ordinary
request.

Exactly `max_new_tokens` tokens are generated (`ignore_eos`). vLLM samples at
least one token, so a prefill-only request samples one, which is dropped.

## 4. Interplay with engine features

| feature | behaviour |
|---|---|
| `torch.compile`, CUDA graphs (on by default) | a step without work keeps both; a decode step with work replays a graph of witt's (§4.1), after a few eager steps of its kind; a prefill with work runs the eager forward |
| async scheduling (on by default) | unaffected: edits and reads are stream-ordered with the forward |
| chunked prefill | each chunk is one forward; positions come from `num_computed_tokens` |
| stopping early | as on SGLang (`docs/sglang-integration.md` §4): a step whose requests all only read ends after the deepest layer they need. vLLM samples a token for every request; a reading one's is thrown away |
| prefix caching | witt requests are salted: they neither reuse nor seed a shared prefix |
| preemption (recompute) | recomputed positions are captured again; the latest capture wins |
| tensor parallelism | sharded sites (`attn_z`, `mlp_act`, the vocabulary-parallel head) are gathered; each rank applies its part of an edit |
| sleep mode | `release`/`resume` (rollout and gradients on one GPU), with `enable_sleep_mode=True` |

### 4.1 Decode graphs with edits and reads in them

As on SGLang (`sglang-integration.md` §4.1, `serving/graph.py`): when a few decode
steps of one kind have run eagerly, a graph that holds their edits' arithmetic
and their reads is recorded, and later steps of that kind replay it.
`vllm/graphs.py` is vLLM's part. What differs:

* The graph has a descriptor of its own in `ModelCudaGraphManager`, vLLM's for
  that batch size plus a label. The manager's own `capture` records it, on its
  dummy batch, while the engine serves.
* A forward compiled by `torch.compile` was traced before witt's hooks existed.
  So the recording runs the model's Python forward, with the kernels of an
  eager step. vLLM's own graphs stay as they are, compiled.
* vLLM's V2 runner picks a step's graph (`dispatch_cg_and_sync_dp`) before
  `prepare_inputs` lays out its batch. The choice is made from the programs
  alone, and the values are written into the buffers at that point.

A step without work replays vLLM's own compiled graph: ordinary requests get the
same tokens as before any edit ran, to the bit.

## 5. Scope and limitations

* The V2 model runner only (vLLM's default when Triton is available); the
  deprecated V1 runner is refused at start.
* Speculative decoding, pipeline, data and context parallelism are refused.
* An ordinary request that shares a step with an edited one runs in witt's graph,
  or eagerly, with it: other kernels than vLLM's compiled forward, so in bf16 a
  near tie between two tokens may fall the other way.
* `attn_pattern` is never formed by vLLM's attention kernels; the compiler
  routes it to the torch backend, as on SGLang.
* A model path that bypasses an anchored module (e.g. a MoE runner that fuses
  the gate into its own GEMM) fails the request with "not reached"; it never
  skips silently.

## 6. Verification

See §8 of `sglang-integration.md` for the suite; the same `tests/test_serving.py`,
`test_engine_graphs.py`, `test_frontend.py`, `test_meaning.py` and
`test_memory_release.py` run on vLLM with `WITT_SERVING=vllm`
(`scripts/test_families.sh`), under the default
configuration (torch.compile, CUDA graphs, async scheduling, prefix cache) and
the conservative one (all off), on the 12 tiny families and Qwen3-0.6B.

Found on the way, and fixed: vLLM forks its workers unless told otherwise
(`VLLM_WORKER_MULTIPROC_METHOD=spawn`); its recurrent state is bf16 by default
(now fp32: `mamba_ssm_cache_dtype`); a custom op that picks its own kernel at
construction (Qwen3-Next's gated delta rule) must keep it in eager steps; and
an uncompiled step makes a rotary table of fp32 one of the model's dtype, in
place of the table vLLM's recorded graphs read, whose memory is then given to
others (gpt-oss: wrong tokens some steps later, or an illegal memory access).
Uncompiled steps have tables of their own now (`OwnTables`). And PyTorch frees
cuBLAS's scratch buffer with any one graph it destroys, while the other graphs,
vLLM's own included, still write there; witt frees its graphs itself
(`docs/sglang-integration.md` §4.1).

Numerics, not bugs, and how the tests tell them apart: vLLM's kernels drift
more than SGLang's on a few deep rows (the chunked-prefill bound is the clean
run's own floor); a decode near-tie is accepted only within three times the RMS
error of the logits the engine's generation computed at that step; and on a
MoE model a near-tied router can send one row to other experts in a
generation and not in its replay (Qwen3-Next: one row in six), so the latent
replay test compares the rows routed alike. Open: on a 1g.10gb MIG slice the
last row of a gpt-oss latent generation was 38% off its replay, which a full
A100 does not reproduce.

What a run through witt takes next to vLLM alone is in [performance.md](performance.md).

## 7. Upgrading vLLM

`WITT_SERVING=vllm witt_python scripts/check_hooks.py` checks, without a GPU,
that every wrapped name exists, that `execute_model` still calls
`prepare_inputs` and passes `need_eager` and `skip_compiled`, and that the
`InputBatch`, `SchedulerOutput` and `NewRequestData` fields the adapter reads
are there.
