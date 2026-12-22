# How SGLang is modified

Target: **SGLang 0.5.22** (newest, released 2026-10-16). The modification is a
pip-installable **SGLang plugin**. It doesn't edit SGLang's source; it uses the
extension points SGLang itself provides.

## 1. Mechanism: SGLang's own plugin framework

SGLang 0.5.22 discovers plugins through the entry-point group
`sglang.srt.plugins` and calls `load_plugins()` first thing in **every**
process (engine, scheduler, detokenizer). This is the same mechanism its
bundled gRPC servicer uses. Our entry point:

```toml
[project.entry-points."sglang.srt.plugins"]
witt = "witt.backends.sglang.plugin:register"
```

`register()` adds AROUND hooks through SGLang's `HookRegistry`, from the table
`HOOKS` in `witt/backends/sglang/plugin.py`. The registry also repoints stale
`from X import Y` bindings in other modules.

| hook target (in `sglang.srt…`) | role |
|---|---|
| `model_executor.model_runner.ModelRunner.forward` | open and close the per-forward context |
| `layers.layer_boundary.stage.StageBoundary.prepare` | `embed`, `resid_mid`, `resid_post`, `attn_out`, `mlp_out` |
| `layers.layer_boundary.residual.batch.final_norm` | the last layer's `mlp_out` and `resid_post`, plus `final_norm` |
| `…runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.can_run_graph` | keep the graph for graph-resident programs (§4.1), else send the batch down the eager path |
| `…runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture` | record graph-resident sites' static-buffer kernels into every decode graph |
| `…runner.prefill_cuda_graph_runner.PrefillCudaGraphRunner.can_run_graph` | send instrumented prefill down the eager path (piecewise prefill graphs are on by default in 0.5.22) |
| `…output_streamer.SchedulerOutputStreamer.build_additional_customized_info` | return captures in `meta_info["witt"]` |
| `…output_streamer.SchedulerOutputStreamer.is_request_level_customized_info_key` | emit them once, when the request finishes |

The last two are SGLang's documented opt-in for per-request output
(`has_additional_customized_info`).

Every other site is reached through PyTorch hooks on **module instances**,
registered once, when a model is first instrumented. Which modules is decided by
the architecture table `witt/core/arch.py` (§2). Each hook's fast path for an
uninstrumented forward is a single global read.

The SGLang adapter is one file, `sglang/plugin.py`: the hooks above, how
stage boundaries are found, SGLang's batch layout and output path. What does
not depend on the engine is shared with the vLLM backend
(`vllm-integration.md`), in `witt/backends/serving/`:

| file | contents |
|---|---|
| `runtime.py` | the scheduler-side state: model attachment, loading programs, capture transfer and results |
| `forward.py` | one forward's work: rows per request (plain integers), groups across requests, and the in-place kernels |
| `hooks.py` | PyTorch hooks on anchored module instances, and the residual join |
| `graph.py` | CUDA-graph-resident sites (§4.1): static buffers, capture, replay |
| `store.py`, `client.py` | the data plane, and the client's bundling and result decoding |

## 2. Where each site lives in SGLang's forward

SGLang 0.5.22 builds decoder layers in three ways. Each needs its own way of
reaching the residual stream. Every way computes the same values, as the oracle
comparisons (§8) check.

### 2.1 Stage boundaries (Llama, Qwen, Mistral, all MoE families, hybrids)

These layers don't pass `(hidden, residual)` around. A sub-layer's output is
recorded as a *pending contribution* on `forward_batch.residual_stream`, and
the next boundary's `prepare()` adds it to the residual with a fused add +
RMSNorm (FP32 accumulation). So at the entry of each `prepare()` the stream
holds:

| hook point | pending contribution | residual | their sum |
|---|---|---|---|
| attention-stage `prepare`, layer 0 | — | — | `embed` (hidden states) |
| attention-stage `prepare`, layer L > 0 | `mlp_out[L−1]` | `resid_mid[L−1]` | `resid_post[L−1]` |
| FFN-stage `prepare`, layer L | `attn_out[L]` | `resid_pre[L]` | `resid_mid[L]` |
| `final_norm` | `mlp_out[last]` | `resid_mid[last]` | `resid_post[last]` |

For hybrid models, the attention stage of a linear-attention layer is its mixer,
so `attn_out` is the mixer's output there.

Coverage:

* **Define stage-boundary layers:** 57 of the 247 model files in 0.5.22. These
  include Llama, Qwen2, Qwen3, Qwen3-MoE/Next/3.5, DeepSeek-V2/V3, Mixtral,
  GPT-OSS and GLM-4.
* **Reuse those classes:** 73 more files, such as Mistral (through Llama),
  Qwen2-VL (through Qwen2), LLaVA, and MTP/EAGLE draft models.
* **No table entry needed:** this mechanism is the same for every such model.

### 2.2 Fused add+norm calls (Gemma 1, 2, 3)

Here a layer passes `(hidden, residual)` explicitly, and the stream is completed
inside a norm call, `norm(x, residual)`. A pre-hook on that norm module sees the
same pair a stage boundary holds, and a post-hook reads the stream it returns.
The table lists which norm calls complete which stream site:

* `input_layernorm` completes `resid_pre`;
* `post_attention_layernorm` (Gemma) or `pre_feedforward_layernorm` (Gemma 2/3)
  completes `resid_mid`;
* `model.norm` completes the last layer's `resid_post`, and its output is
  `final_norm`.

For Gemma 2/3 the component joining the stream is the post-norm'd block output,
which is exactly what `attn_out`/`mlp_out` mean.

### 2.3 Explicit residual adds (GPT-2, OLMo 2)

Here the add is Python (`hidden = residual + x`), so every site is a module's
input or output:

* `resid_pre` is a decoder layer's input;
* `resid_mid` is the input of the module after the first add (`ln_2`, or
  OLMo 2's `mlp`);
* `attn_out`/`mlp_out` are block outputs (OLMo 2: its post-norms).

An in-place edit of a module's input is an edit of the stream, because the
residual variable aliases the same tensor.

### Inner sites, all families

From the table, matched by name within each layer:

| site | anchor | exists |
|---|---|---|
| `attn_z` | input of `self_attn.o_proj` (GPT-2: `attn.c_proj`) | softmax-attention layers |
| `router_logits` | `router_logits` input of the MoE block's `TopK` | MoE layers |
| `mlp_act` | input of `mlp.down_proj` (GPT-2: `mlp.c_proj`) | dense-MLP layers |

Every SGLang MoE block computes `topk(hidden, router_logits)`, so one anchor
covers all of them. An edit there changes which experts are selected and how
they are weighted.

The runtime records which sites a loaded model actually has. A program naming
any other site is refused at load with a reason. Unsupported architectures are
refused with a clear error: those that neither use stage boundaries nor appear
in the table, such as InternLM2.

### Order and exactness

Order at each point where a component joins the stream:

1. edit the component;
2. read the component;
3. edit the stream (before the add);
4. read the stream (after it).

Step 4 reads exactly the value the next layer consumes.

**Exact `set`.** A stream `set` writes the target into the contribution and
zeros the residual, so the kernel's FP32 add produces exactly the target. Every
other edit but `scale` touches only the contribution, so the fused path is
preserved. The tests check bit-exact read-back of `set` at every site, on every
family.

## 3. Request lifecycle and the data plane

```
client (one execute call)                scheduler process
─────────────────────────                ─────────────────
validate programs; bundle "witt-<uuid>"
write ONE bundle → /dev/shm store ─────▶ (first forward containing any of its rids)
engine.generate(rid = <bundle>.<i>,        load the bundle once; every op value,
                cache_salt = rid) ──────▶  basis and transform argument to the GPU in
                                           one copy per dtype; validate per request
                                         every forward:
                                           plan rows (CPU, integers) → edits/reads at
                                           hooks → one async D2H of the forward's
                                           captures + event
                                         every step's finished requests:
                                           assemble in position order; ≤ 64 KiB inline,
meta_info["witt"] ◀─────────────────────   the rest of the step in ONE safetensors file
```

* Control goes through SGLang's ordinary request path, while tensors go through
  shared memory. That keeps the plugin independent of SGLang's msgspec request
  schema, which changes between versions.
* A call costs a constant number of files, not one per request: one bundle in,
  one result file per scheduler step out. The client reads each file once.
* Only rids that start with `witt-` are looked up, so ordinary traffic never
  touches the store.
* Captures move to pinned host memory at the end of each forward, mirroring
  SGLang's own routed-expert capturer. GPU memory never accumulates them.
* **Live reads** (a monitor's, `witt.monitor`) also leave while the request
  runs. At `begin_forward` the runtime takes the input ids of their requests'
  rows (`forward_batch.input_ids`, on the forward's stream); at the end of the
  forward their rows and those tokens join its one copy to pinned memory, and
  a thread in the scheduler process (`LiveStream`) waits on that copy's event
  and writes them to `events/`, the forwards done by then in one file. The
  tokens come over in one asynchronous copy of the forward's input ids, taken
  at `begin_forward`: no index goes to the device, which would synchronize the
  stream. The client's reader thread takes
  each file as it appears (polling every millisecond) and hands the rows to
  the monitor. The scheduler never waits for this; a finishing request waits
  until its last rows are written, so they reach the client before its result.

### 3.1 Outputs and on-device reductions

* **`logits` reads** are computed by the plugin from the final norm's output: only
  the read rows go through the model's LM head (and its final soft-capping).
* **Transforms** (`project`, `gather`, `logprob`, `topk`, SAE `features`) run on
  the gathered rows before the device-to-host copy, so a projection onto k
  directions moves d/k as many bytes. Requests of one call that share a
  transform argument (the same basis, the same SAE encoder) share one read
  group: one gather and one transform per site for the whole batch.
* **`lens` reads** take residual-stream rows through the final norm module's
  `forward` (its hooks belong to the real stream), the LM head and the
  soft-capping, in chunks of 1024 rows, then their reduction: a logit lens with
  top-k moves 2k numbers per row, never a vocabulary row.
* **Latent feedback** (`feedback` op): each request gets a hidden-size device
  buffer. A read at the source site writes its row into the buffer instead of
  returning it, and a `set` on `embed` reads it in the next forward. Decode
  computes one position per step, so one row is in flight; the plan cache
  keeps hitting because the buffer is the same object every step. Those steps
  decode eagerly (a `set` is not graph-resident).
* **Activation-dependent edits** (`project_out`, `feature_set`,
  `feature_scale`, `lowrank`) compute their change (`witt.edits.delta`) from
  the whole stream (`c + r` on a fused site) and add it into the contribution
  `c`, so the fused add+norm path is kept.
* **`next_logprob` reads never reach the plugin.** The client asks SGLang for its
  own per-token log-probabilities (`return_logprob`, `logprob_start_len` at the
  earliest read position), which SGLang computes on the device from the same,
  edited, hidden states. A program made only of such reads stays an ordinary
  request: no plugin work, CUDA graphs kept.

## 4. Interplay with engine features (all tested)

| feature | handling |
|---|---|
| CUDA graphs (decode, piecewise prefill) | Clean batches keep their graphs. A decode batch keeps its graph when every instrumented program is graph-resident (§4.1); otherwise, and for all instrumented prefill, the gates send the batch down the eager path. |
| Overlap scheduling | 0.5.22 overlaps with CUDA streams on one thread. Captures are copied on the forward stream with an event and waited on at finish. The extra decode step overlap may run after finish is excluded by position, so results don't depend on the scheduler mode. |
| Chunked prefill | Programs use absolute positions, and each chunk gets its own window. |
| Stopping early | When every request in a batch only reads (no tokens, no log-probabilities from SGLang), the forward ends after the deepest layer they need: later decoder layers return what that one did (`serving/hooks.Passable`), which is what the final norm takes. The depth is a request's whole program's, so each chunk of a prefill has the layers a later chunk attends through. The skipped layers' KV is under the request's own salt and is never read. A batch with an ordinary or a generating request runs whole, and so does tensor parallelism. Qwen3-4B, 64 prompts of 512 tokens: 1,132 → 124 ms at layer 1, 1,135 → 649 ms at layer 18 of 36. |
| Prefix (radix) cache | Each instrumented request carries a unique `cache_salt`. It never reuses a cached prefix (so every position is computed and patched), and its patched KV can never be matched by another request. Clean requests keep the cache. |
| Retraction / re-prefill | A recomputed position keeps its latest capture. |
| Batching | Requests own disjoint rows, so edits never leak. This is checked bitwise. |

### 4.1 CUDA-graph-resident decode edits

Decode is launch-bound on small models, and an eager decode step costs up to
1.6× a graph replay. For the common decode-time programs, adds (steering) and
reads at the residual stream and the components joining it, the edits live
inside SGLang's decode graphs instead:

* **Configured at engine start**: `witt.load(..., graph_sites={"resid_post": "all"})`
  (sites: `embed`, `attn_out`, `resid_mid`, `mlp_out`, `resid_post`; every model:
  stage boundaries record at the boundary, the architecture-table families in
  their module hooks).
* **Captured**: while SGLang captures its decode graphs, the hooks run as in
  any forward, with a capture context (`Runtime.capture_ctx`) in which each
  configured site's work is two kernels on static buffers sized for the largest
  graph batch: *add the delta buffer* (on the contribution, so the fused
  add+norm path is kept) and *copy into the capture buffer*.
* **Replayed**: when every instrumented request of a decode batch only adds and
  reads at configured sites, the gate writes the batch's deltas into the buffers
  (the same row kernels as the eager path) and lets SGLang replay. After the
  forward, reads are gathered from the capture buffers and the deltas are zeroed,
  so a later clean batch sees nothing.
* **Cost**: two tiny kernels per configured site per decode step, for every batch;
  so configure only the sites an experiment needs. Anything else (other ops,
  other sites, prefill) still runs eagerly, exactly as before.

## 5. Failure model

Nothing in the runtime raises into SGLang, because an exception there would
kill the engine. All index math is computed and bounded on the CPU before any
GPU kernel runs, since a device-side assert is unrecoverable. A failure marks
only the affected request: from its next forward it runs unmodified, and the
client raises `BackendError` with the reason. Example: a program compiled for
another model is rejected with `program compiled for hidden_size=7, model has
1024`, and the engine keeps serving.

**No silent skips.** An edit that silently doesn't happen is the worst outcome
for an intervention tool. SGLang's `HookRegistry` only *logs* a target it
cannot patch and carries on, so the runtime enforces the result directly:

* every site with planned work runs **exactly once per forward**;
* it runs on a tensor holding the **forward's full batch**.

Otherwise the requests with work at that site fail, with messages such as:

* `resid_mid[3] was not reached in this forward: a witt hook is inactive …`
* `attn_z[5] holds 16 rows, the forward has 32`

This catches an inactive hook, a CUDA graph replayed in place of the eager
path, a model path that bypasses a hook, and micro-batched execution (which
would also misalign rows). The check costs a few set operations per forward.

## 6. Scope and limitations

* **Sampling with both `top_k` and `top_p`:** SGLang takes the nucleus over the
  whole distribution (its cumulative sum runs before the top-k mask), while
  the torch backend and vLLM take it over the top-k tokens renormalized. With
  both set, SGLang keeps the same or more tokens. Greedy decoding and either
  filter alone agree on all three. (Its flashinfer path applies them jointly
  too, unless a request in the batch uses min-p.)
* **Models:**
  * any model whose decoder layers use stage boundaries (§2.1);
  * Gemma 1/2/3, GPT-2 and OLMo 2 through the architecture table (§2.2, §2.3);
  * another family is a table entry plus a tiny checkpoint in
    `scripts/make_tiny.py` to test it with.
  * Tested families are listed in §8.
* **Hardware notes, not witt limits:** on A100, SGLang cannot run two things,
  even without witt:
  * DeepSeek-V3's router (biased grouped top-k needs a FlashInfer kernel for
    newer GPUs);
  * OLMo 2's default attention backend (FA3), unless
    `attention_backend="triton"` is set.
* **Parallelism:** tensor parallelism is supported: sharded sites (`attn_z`,
  `mlp_act`) are translated into each rank's columns, reads of them and of
  logits are all-gathered, and rank 0 returns results. Basis and SAE edits on a
  sharded site are refused. Pipeline and data parallelism are refused with a
  clear error.
* **Attention patterns** (`attn_pattern`) are never formed by the engine's
  fused kernels; the compiler runs states that read them on the torch backend.
* **Not supported:** speculative decoding, and `resid_post` capture at the last
  layer of MoE models whose final norm is fused with the expert finalize.
* **Server mode:** programs travel through shared memory, so an HTTP client
  must be on the same host.
* **Platform:** SGLang ≥ 0.5.12 ships only glibc-2.34 wheels, and Berzelius
  runs RHEL 8 (glibc 2.28). So SGLang runs from its official image under
  Apptainer, with this package in an overlay venv (`scripts/setup.sh`).

## 7. Performance

**Research workloads** (`scripts/bench.sbatch`: Qwen3-0.6B, bf16, one 1/7 A100
MIG slice, 2026-10-26):

| workload | SGLang engine | torch engine |
|---|---|---|
| activation patching, 308 variants | 475–586 variants/s | 589 variants/s |
| attribution patching (forward + backward) | 0.20 s | 0.14 s |
| RL step, B = 16, 16 tokens (rollout, replay, backward) | 0.50 s; 0.28 s graph-resident | 0.68 s |
| collection, full rows | 4,171 tok/s | 3,454 tok/s |
| collection, 8-direction projection | 7,009 tok/s | 3,786 tok/s |
| steered generation, B = 32 (clean: 3,443) | 1,665 tok/s eager; 3,454 graph-resident | 891 tok/s |
| logit-lens top-5 at every layer, every generated token | 326 tok/s | 203 tok/s |
| replay + backward, B = 16, 128 tokens, layers checkpointed | (engine holds half the slice: out of memory) | 0.74 s, +1.9 GiB (0.96 s, +3.3 GiB without) |

Short prompts favour the torch engine on this slice: SGLang spends 0.64 ms per
plain request in scheduling and IPC (`scripts/bench_engine.py`), and an
instrumented request 1.0–1.1 ms. Where the engine wins is decoding and wide
reads: generation, collection, and anything graph-resident.

**Eager instrumentation overhead** (earlier measurement, `scripts/bench.py`;
batch 32, fresh random prompts per run): times relative to clean requests on
the same engine.

| scenario | decode-heavy (128 + 64 tokens) | vs clean **eager** | prefill-only (512 tokens) |
|---|---|---|---|
| minimal program (1-row read) | 1.63× | 1.03× | 1.02× |
| steer 1 layer, all positions | 1.62× | 1.02× | 1.01× |
| steer all 28 layers | 1.99× | 1.26× | 1.27× |
| read 4 layers, generated positions | 1.86× | 1.16× | 1.03× |
| read every layer at every position | 3.60× (334 MB) | 2.24× | 1.86× (896 MB) |

* For light programs, nearly all the decode cost is **eager mode**. Instrumented
  batches don't replay CUDA graphs, and on this small, launch-bound model graphs
  are worth 1.6× by themselves. Against an eager baseline the framework adds
  2–3%. Larger models are less launch-bound, so the gap shrinks.
* The hot path is optimized as follows:
  * planning runs in plain integers, and the device plan is **cached across
    steady-state decode steps** (80 builds against 1,240 hits in the
    benchmark);
  * contiguous rows are edited as slices;
  * a batch-wide decode edit is one `index_add_` / `index_copy_`;
  * all reads at a site are one `index_select`;
  * one device-to-host copy per forward;
  * large results are raw safetensors in `/dev/shm`.
* **CUDA-graph-resident decode edits (§4.1) remove the eager penalty** for
  adds and reads at configured sites (`graph_sites={"resid_post": "all"}`;
  `scripts/bench_workloads.py`, B = 32, 64 new tokens, same slice):

  | generation | tokens/s |
  |---|---|
  | clean | 3,388 |
  | steered at one layer, every generated position | 3,410 |
  | steered, and reading a layer at every generated position | 3,287 |

  A latent-RL rollout (B = 16, 16 tokens, steered) takes 0.17 s graph-resident
  against 0.35 s eager.

**Monitoring** (`witt.monitor`, `scripts/bench_monitor.py`: Qwen3-0.6B, one
A100-80GB, batch 32, 128-token prompts, 64 new tokens, a projection at layer 14
on every generated position, reported live against read at the end):

| SGLang | read at the end | monitored | events |
|---|---|---|---|
| eager | 1,555 tok/s | 1,501 (1.036×) | from 64 ms to 1,318 ms, run 1,340 ms |
| graph-resident read | 8,599 tok/s | 8,347 (1.030×) | from 43 ms to 220 ms, run 240 ms |

The engine's share is one asynchronous token copy per forward and a queue
put; files are written by a thread that merges the forwards queued by then
into one raw file (two tensors), so it takes little of the scheduler's GIL.
Writing one safetensors entry per request instead cost 1.6× graph-resident.

## 8. Verification

The tests run on a GPU through `scripts/test.sbatch` (one model) or
`scripts/test_families.sh` (every family), or with `srun` inside an
allocation. Layers are chosen as fractions of depth and sites from the model's
spec, so one suite runs on every architecture.

* **Oracle:** an independent HF-transformers backend (`backends/reference.py`), hooked
  through the same architecture table. It is itself checked against
  transformers' `hidden_states`, logits, `model.generate`, the identities
  between sites, and router edits acting before expert selection.
* **SGLang tests** (`tests/test_sglang.py`, plus `test_graph_resident.py`,
  `test_memory_release.py`, `test_tp.py`):
  * parity with the oracle at every site the model has, clean and under every
    op kind (SAE and low-rank edits included);
  * natural router logits at the first MoE layer;
  * bit-exact `set` at every site, `router_logits` included;
  * residual-stream identities inside SGLang at every layer;
  * decode-time steering, eager and CUDA-graph-resident, and bitwise
    non-interference with clean neighbours in the same graph;
  * logits and every on-device transform (logprob, gather, project, top-k,
    SAE features, lens) against the fp32 torch backend;
  * latent feedback against the oracle;
  * chunked prefill across 4+ chunks; prefix-cache isolation; the large-result
    store path; error reporting with engine survival; 16 concurrent edited
    requests; the full compile + session pipeline;
  * tensor parallelism across two GPUs (sharded sites, logits, lens, steering).
* **CPU-runnable tests** (compiler, frontend, torch backend against the oracle,
  methods, runtime kernels against naive references, the no-silent-skip guard):
  `scripts/cpu_families.sh` runs them on every family, a CPU job each.

**Random-weight checkpoints.** `scripts/make_tiny.py` writes one checkpoint per
family. These are about 80M parameters each, with the real layer structure and
random weights, saved in bf16 so engine and oracle start from identical values.

**Two rules keep bf16-vs-fp32 comparisons exact without hiding bugs:**

* **Routing pinned to the oracle's own.** MoE expert choice is discrete: where
  two router logits nearly tie, bf16 and fp32 can pick different experts, and
  that token's MoE output becomes incomparable. So for each cross-backend
  comparison the fp32 oracle runs the program first. Both backends then get
  its router logits at every MoE layer, rounded to bf16 with exact ties broken
  by one ulp in fp32 order, and both route as the fp32 model does. Pinning to
  anything else is wrong for trained models. With arbitrary experts, even
  transformers' own bf16 run diverges from its fp32 run, to a row cosine of
  0.23, on Qwen1.5-MoE. Natural routing is also compared unpinned, at the
  first MoE layer.
* **Near-tie tokens.** A greedy token may differ only where the oracle's own
  logit gap between the two candidates is within bf16 noise. Captures are
  compared over the tokens both backends agree on.

**Results** (SGLang 0.5.22, A100 MIG slice, snapshot `61bf735`, 2026-10-26).
Each job runs the whole suite under SGLang's default configuration, the
frontend suite on the SGLang engine, the memory-release test, and the SGLang
tests again with overlap scheduling, CUDA graphs and radix cache off:

| model | layers | whole suite | frontend on SGLang | all three off |
|---|---|---|---|---|
| tiny qwen3 | stage boundaries, dense | 183 passed | 33 passed | 27 passed |
| tiny qwen3_moe, qwen2_moe (shared expert), mixtral, gpt_oss | stage boundaries, MoE | 185 passed each | 33 passed each | 28 passed each |
| tiny deepseek_v2 | stage boundaries, MLA + MoE + dense layer | 186 passed | 33 passed | 29 passed |
| tiny qwen3_next | stage boundaries, linear attention + MoE | 185 passed | 33 passed | 28 passed |
| tiny gemma, gemma2, gemma3 | fused add+norm | 183 passed each | 33 passed each | 27 passed each |
| tiny gpt2, olmo2 | explicit adds | 183 passed each | 33 passed each | 27 passed each |
| Qwen3-0.6B | stage boundaries, dense | 183 passed | 33 passed | 27 passed |

Two GPUs (two full A100s, `scripts/test_tp.sbatch`): 5 of 5 tests pass on tiny
qwen3, qwen3_moe, gemma2 and Qwen3-0.6B: SGLang tensor parallelism (sharded
sites, edits across the shard boundary, logits and lens through the
vocabulary-parallel head, decode steering), and the torch backend with its
layers split across the GPUs (edits, reads and gradients against one GPU).

Earlier rounds also passed on SmolLM2-135M (Llama), Qwen2.5-0.5B (Qwen2) and
Qwen1.5-MoE-A2.7B (60 experts, top-4, shared expert; on a full 40 GB A100 with
the fp32 oracle on the CPU, `WITT_ORACLE_DEVICE=cpu`).

Skips are sites a model doesn't have: router tests on dense models, and
`mlp_act` on models whose layers are all MoE.

## 9. Upgrading SGLang

The integration depends on these SGLang contracts:

* the 8 hook targets above;
* the module names in `witt/core/arch.py`, and `TopK(hidden, router_logits)` in
  MoE blocks;
* `ForwardBatch.rids` and the CPU extend/prefix/seq lengths;
* `ResidualStream(pending, residual)` with plain-add updates;
* the `customized_info` output path.

After an upgrade:

1. Run `witt_python scripts/check_hooks.py`. It needs only imports and no GPU,
   and `scripts/setup.sh` runs it too. Every target must report `patched`.
   A renamed target shows as `MISSING` and the script exits 1, whereas SGLang
   itself only logs `Failed to apply hooks to …` and starts anyway.
2. Run the test suite on every family: `scripts/make_tiny.py`, then
   `scripts/test_families.sh`.

If an inactive hook still slips through, requests fail with a clear error
rather than returning unedited results (§5).
