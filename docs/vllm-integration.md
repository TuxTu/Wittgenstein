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
| `witt_take` | once per call, after `generate` returns | assembles the call's captures; returns manifests |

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
4. After `generate` returns, `witt_take` assembles each request's captures in
   position order: inline in the RPC's reply up to 64 KiB, else one store file
   for the call. Under tensor parallelism rank 0 returns the captures, and any
   rank's error fails the request.

Live reads (a monitor's) leave while the request runs, as on SGLang
(`docs/sglang-integration.md` §3): the runtime takes the forward's
`InputBatch.input_ids` rows in `prepare_inputs`, and a thread in the worker
process writes each forward's live rows and tokens to the store once their
copy is done; `witt_take` waits for those writes, so they reach the client's
reader before the results.

Next-token log-probabilities are vLLM's own (`logprobs=0`,
`prompt_logprobs=0`; vLLM's default `raw_logprobs`, before temperature), from
the same edited hidden states. A program made only of them stays an ordinary
request.

Exactly `max_new_tokens` tokens are generated (`ignore_eos`). vLLM samples at
least one token, so a prefill-only request samples one, which is dropped.

## 4. Interplay with engine features

| feature | behaviour |
|---|---|
| `torch.compile`, CUDA graphs (on by default) | instrumented steps run the eager forward; other steps keep both |
| `graph_sites` (opt-in) | the model is not compiled (`compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}`); `witt_install` captures the decode graphs again with the resident sites' buffers in; a step whose witt requests only add and read at resident sites replays its graph (§4.1) |
| async scheduling (on by default) | unaffected: edits and reads are stream-ordered with the forward |
| chunked prefill | each chunk is one forward; positions come from `num_computed_tokens` |
| stopping early | as on SGLang (`docs/sglang-integration.md` §4): a step whose requests all only read ends after the deepest layer they need. vLLM samples a token for every request; a reading one's is thrown away |
| prefix caching | witt requests are salted: they neither reuse nor seed a shared prefix |
| preemption (recompute) | recomputed positions are captured again; the latest capture wins |
| tensor parallelism | sharded sites (`attn_z`, `mlp_act`, the vocabulary-parallel head) are gathered; each rank applies its part of an edit |
| sleep mode | `release`/`resume` (rollout and gradients on one GPU), with `enable_sleep_mode=True` |

### 4.1 Graph-resident decode edits

The mechanism is SGLang's (`sglang-integration.md` §4.1, `serving/graph.py`):
each resident site gets a delta buffer added to it and a capture buffer it is
copied into, both recorded into every decode graph. Two things differ on vLLM:

* The hooks must be in the forward vLLM captures, and a torch.compile'd
  forward was traced before they existed. With graph sites the model is
  therefore not compiled, and its FULL decode graphs are captured again at
  `witt_install`, through the hooks, with `Runtime.capture_ctx`.
* vLLM's V2 runner picks a step's graph (`dispatch_cg_and_sync_dp`) before
  `prepare_inputs` lays out its batch. The choice is made from the programs
  alone: a step keeps its graph when every witt request it schedules only adds
  and reads at resident sites (`VLLMRuntime.resident`). The deltas are written
  once `prepare_inputs` has given the rows, the reads gathered after the
  replay. A prefill, or a batch larger than the largest graph, runs the same
  hooks eagerly.

Clean requests replay graphs whose deltas are zero: bitwise unchanged
(`test_clean_requests_after_resident_edits_are_unaffected`).

## 5. Scope and limitations

* The V2 model runner only (vLLM's default when Triton is available); the
  deprecated V1 runner is refused at start.
* Speculative decoding, pipeline, data and context parallelism are refused.
* Without `graph_sites`, an instrumented step runs eagerly, and so do the
  clean requests that share its batch. With them, only steps with other work
  (sets, dependent edits, reads elsewhere) do.
* `attn_pattern` is never formed by vLLM's attention kernels; the compiler
  routes it to the torch backend, as on SGLang.
* A model path that bypasses an anchored module (e.g. a MoE runner that fuses
  the gate into its own GEMM) fails the request with "not reached"; it never
  skips silently.

## 6. Verification

See §8 of `sglang-integration.md` for the suite; the same `tests/test_serving.py`,
`test_graph_resident.py`, `test_frontend.py` and `test_memory_release.py` run on
vLLM with `WITT_SERVING=vllm` (`scripts/test_families.sh`), under the default
configuration (torch.compile, CUDA graphs, async scheduling, prefix cache) and
the conservative one (all off), on the 12 tiny families and Qwen3-0.6B.

Found on the way, and fixed: vLLM forks its workers unless told otherwise
(`VLLM_WORKER_MULTIPROC_METHOD=spawn`); its recurrent state is bf16 by default
(now fp32: `mamba_ssm_cache_dtype`); a custom op that picks its own kernel at
construction (Qwen3-Next's gated delta rule) must keep it in eager steps.

Numerics, not bugs, and how the tests tell them apart: vLLM's kernels drift
more than SGLang's on a few deep rows (the chunked-prefill bound is the clean
run's own floor); a decode near-tie is accepted only within three times the RMS
error of the logits the engine's generation computed at that step; and on a
MoE model a near-tied router can send one row to other experts in a
generation and not in its replay (Qwen3-Next: one row in six), so the latent
replay test compares the rows routed alike. Open: on a 1g.10gb MIG slice the
last row of a gpt-oss latent generation was 38% off its replay, which a full
A100 does not reproduce.

Throughput (Qwen3-0.6B, one A100-80GB, batch 32, 128-token prompts, 64 new
tokens; `scripts/bench.py`):

| configuration | clean | steer 1 layer | steer every layer |
|---|---|---|---|
| default (compiled; steered steps eager) | 27,417 tok/s | 4,117 (6.68×) | 3,495 (7.87×) |
| `enforce_eager` | 4,795 tok/s | 4,511 (1.06×) | 3,710 (1.29×) |
| `graph_sites` (no compile, FULL decode graphs) | 23,039 tok/s | **22,684 (1.02×)** | **13,911 (1.66×)** |

Monitoring (`witt.monitor`, `scripts/bench_monitor.py`, same batch, a
projection at layer 14 on every generated position, reported live against read
at the end): eager 1,361 → 1,325 tok/s (1.027×), graph-resident 7,520 → 7,407
tok/s (1.015×); events arrive from 60 ms to 257 ms of a 270 ms run.

Prefill-only (512-token prompts): 1.03–1.14× for one steered layer in every
configuration. "Every layer" with four resident modules per layer pays one add
and one capture copy per site per step; resident sites limited to the ones a
program uses cost less.

## 7. Upgrading vLLM

`WITT_SERVING=vllm witt_python scripts/check_hooks.py` checks, without a GPU,
that every wrapped name exists, that `execute_model` still calls
`prepare_inputs` and passes `need_eager` and `skip_compiled`, and that the
`InputBatch`, `SchedulerOutput` and `NewRequestData` fields the adapter reads
are there.
