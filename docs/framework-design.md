# Wittgenstein framework design

Status: **target settled** (2026-10-25); front end redesigned 2026-11-16 (§3).
This is the plan the framework is built against; each section ends in something
testable. It extends, and never contradicts, the settled items of
`frontend-design-record.md`.

## 1. What it is for

Three research workloads drive every decision (from the project brief):

| workload | needs |
|---|---|
| **Latent reasoning**: read/steer hidden states while models generate | fast generation with reads and edits at generated positions; batch scale |
| **Latent RL**: learn interventions (steering vectors, edits) from rewards | rollouts at engine speed **and** gradients of log-probabilities w.r.t. intervention parameters |
| **Circuits**: activation/path patching, attribution, ablations | many patched variants per experiment; gradients w.r.t. activations; logit/log-prob metrics |

Plus, across all three: dataset-scale activation collection (probes, SAEs),
memory-bounded captures, every architecture family the serving engines run,
and no lock-in to one serving engine.

Non-goals (settled): KV-cache or prefix-cache reuse across runs; computed
values as tensor subclasses (they are plain tensors, and the lazy handle is a
type of its own); a separate activation-space object.

## 2. Layers

```
frontend      witt.Model · ActivationRef at every depth (roots: Prompt / Chat / Generation / PromptGroup)
              torch itself · witt.compute(...)                       (witt/frontend/)
   │  lowers to
IR            Prompt · Patch · Region · Read · Value (Const/Read/Apply) · Run      (witt/ir.py)
sheet         a prompt's table of hidden states: records as written, the trace
              of a unit, which edit a unit is filed under                (witt/sheet.py)
store         every hidden state that is kept, and only what was referred to (witt/store.py)
   │  plan(): states, stages, backend per state, capture unions
   │  lower(): wire programs, each state's records resolved           (witt/compile.py, resolve.py)
   │  execute: a run returns only the blank entries                   (witt/execute.py)
wire          WireOp · WireRead (+ transform) · Positions             (witt/wire.py)
   │
backends      serving engines: forward + generation at engine speed, continuous batching
                sglang · vllm   adapters (witt/backends/sglang, witt/backends/vllm)
                serving         what they share: runtime, kernels, hooks, store, client
              torch    differentiable, batched; teacher-forced replay; gradients
              reference  one-request HF oracle, for tests only
core          sites/ModelSpec · architecture table                    (witt/core/)
```

Each layer only knows the one below. The frontend never sees a backend
(`witt/loading.py` is the one module that knows both: `witt.load` opens the
backends and hands them to a `Model`); a backend never sees a prompt object.

## 3. Frontend

One principle: **the code behaves as if every line ran at once, as in PyTorch;
laziness defers only the work.** A user who knows PyTorch and nothing of the
framework can read activations, edit them and run inference with `witt.load`,
`m.prompt`, the address, and torch.

Settled in the design record, kept verbatim: prompt → token → layer → module,
strict left-to-right binding, module is exactly one name, places are flat
snapshot views, the prompt owns the aggregated patch list, version = number of
patches, writes append, reads snapshot at prefix creation.

Decided here (the record's open items; `witt/frontend/`):

* **One type, `ActivationRef`, at every depth** (`ref.py`): the prompt (the
  root, `roots.py`), `p[3]`, `p[3][5]` and `p[3][5].resid_post` are the same
  type, each a flat view (`address.Location`) one axis narrower; so is a
  value computed from them. It is witt's own class, not a `torch.Tensor`
  subclass. With its module bound it is used as a tensor: it keeps a shape
  and a dtype (a shared meta tensor, no storage), and `__torch_function__`
  records every torch call it is passed to as an IR node and returns another
  ref. Its operators, methods and properties are torch's, forwarded by the
  class to that one entry point (`ref._forward`, `ref._OPERATORS`). The shape
  comes from running the same call on meta tensors, at the line that writes
  it (memoized by argument shapes: a sweep repeats a few). A call whose
  result's shape depends on the data is computed at once. `[]` binds the next
  axis until the module is bound (`address.bind`) and indexes the value after,
  so narrowing an address never collides with indexing a value. Uses that ask
  for a real tensor get the computed value (`__dlpack__`, `__array__`,
  `x.cpu()`).
* **Observation computes.** `print`, `item`, `float`, `bool`, `tolist`,
  `numpy`, `cpu`, `to(device)` compute the value, once; the handle keeps it. A
  computed value is a plain tensor on the CPU, never a subclass.
* **In-place is an edit; nothing else is.** On an activation, PyTorch's
  in-place operations record patches: `+=`/`add_` an `add`, `*=` a `scale` (by a
  number) or a `mul` (by a tensor), `zero_` a `scale` by 0, assignment /
  `copy_` / `fill_` a `set`; any other in-place method `f_` is a `set` of
  `f(x)`, reading the place as it is (two stages; not at positions a generation
  has yet to produce). On a part of an activation that no address names (one
  feature, a list, a mask, `x.T[0]`), one patch on the tokens and layers named,
  whose value leaves the other features alone: 0 in an `add`, 1 in a `mul`,
  `NaN` in a `put` (`frontend/inplace.py`). Pure methods never edit. witt's own
  edits follow PyTorch's naming: a trailing underscore.
* **Views.** Indexing an activation by tokens, layers, heads or a run of
  features gives a narrower place: a `Location` of the same root (flat, never
  a pointer to the wider one). It shares edits with the handle it was taken
  from, as a slice shares memory with its tensor. Any other index is a value.
* **Eager semantics, kept honest.** A tensor read before an edit keeps its
  value. A plain tensor written into an edit or an expression is used as it
  was: its in-place version counter is recorded, and a later in-place change
  is reported instead of silently read. A tensor that requires grad is a
  parameter, read when the model runs: states that depend on one are
  *parametric* and never served from the store.
* **A reference holds no numbers.** An activation is an address, and every
  look at it reads the store (§4a); `h.cpu()` is a copy. A value computed from
  activations keeps its own result.
* **Reductions are recognized, not called** (`pushdown.py`): `x @ B.T`,
  `F.linear`, `logits[..., ids]`, `log_softmax(-1)[..., ids]`,
  `topk`/`argmax`/`max` and `sae.encode(x)[..., ids]` become read transforms
  (§4). Each rewrite returns what the plain call would; what no rule covers is
  evaluated from the whole activation. `x.lens()` and `logits.next_logprob()`
  are the two reductions torch has no spelling for.
* **Gradients are PyTorch's**: `torch.autograd.grad(f, [activation or leaf])`,
  `f.backward()`, `x.retain_grad()` / `x.grad`; `torch.no_grad()` plans every
  state as non-differentiable. A patch value that requires grad makes its
  state differentiable.
* **Prompt group**: `model.prompts([...])` is a root over many prompts with a
  leading member axis. A write broadcasts to every member; a read stacks.
  Token selections that would be ragged across members are an error to read,
  never padding; they can still be edited (a ref that is a place without a
  value, `ActivationRef._why`, as are the positions a generation will produce).
* **Symbolic token spans**: `witt.GEN` (positions a generation will produce),
  `witt.ALL`, and chat spans (`chat.user[0]`). Under left-to-right binding a
  span binds the token axis; `span[i]` sub-selects within it.
* **Outputs as last-layer modules**: `final_norm`, `logits`. Sugar:
  `p[-1].logits` is `p[-1][-1]["logits"]`. Attention sites have a head axis:
  `attn_z` is (heads, head_dim), `attn_pattern` (heads, keys).
* **One plan for many values**: `witt.compute(*values)` plans everything given
  in one call, so all of it is batched together.
* **Generation**: `p.generate(n, **sampling) -> Generation` (runs when looked
  at; `.text`, `.tokens`, `.token_ids`). `gen.logprob()` is the teacher-forced
  log-probability of the generated tokens under the prompt's patches. It is
  differentiable, so latent RL is rollout (engine) + replay (torch) in one
  graph. `p.clone()` branches a prompt with its edits.

## 4. Compiler

* **Backend assignment**: a state runs on `torch` iff a patch value or a read
  it serves requires grad (propagated back along state dependencies) and grad
  mode is on, otherwise on the forward backend (a serving engine when one is
  loaded).
* **What a run returns**: only the entries the plan reads that the store
  lacks (`State.fetch`); a state with nothing blank does not run.
* **Edits are resolved per state** (`resolve.py`): a record hidden behind a
  later `set` is dropped, `set` / `put` / `add` / `scale` / `mul` on the same
  tokens compose into one step, single-token records are stacked. Each state from its own
  records, which are never rewritten.
* **Read transforms** lower onto the wire, so they run where the activation
  is: `project(basis)`, `gather(cols)`, `logprob(token_ids)`, `next_logprob`,
  `topk(k)`, SAE `features`, and `lens` (final norm + unembedding of any
  residual-stream site, tuned or not), which chains into any of the others.

## 4a. The sheet and the store

Where hidden states are kept, and how an edit affects what is kept
(decisions: `docs/frontend-design-record.md` §5a).

* **The sheet** (`sheet.py`) is a prompt's table, token × layer × module:
  complete as a table of addresses, holding no numbers. It holds the prompt's
  edits as records, one an edit for its whole region, in the order written. The
  *trace* of a unit is the records whose region contains it; it is looked up
  from the records, never stored a unit (`p.edits`, `place.edits`).
* **The rectangular rule.** An edit at token T, layer L can change only the
  units at tokens ≥ T and layers ≥ L. So the last record that *reaches* a unit
  names the state of that unit, and `Sheet.filed(version, layer)` gives it for
  a whole layer as a few consecutive ranges of tokens, from the corner of each
  record alone.
* **The store** (`store.py`) is the one place numbers are kept: an *entry* is
  the vector of one token at one layer and module (or the part a read took).
  It is a container given an index: whose tables (every prompt has its own),
  the layer and module, the token, and the *time* (which of the prompt's
  edits, in the order written, `filed` names; 0: none). A unit can have
  several vectors, one a time; each is valid for its time, always. Hence: a
  read finds what an earlier read of the same unit kept, whichever reference
  asks; an edit blanks only its rectangle, and a reference made before it
  still finds what it showed. A clone starts with a copy of its parent's
  index, the versions its state can read, pointing at the same vectors
  (`Filing.copy`). So does a prompt that only begins as its parent does (a
  step, a longer chat: `frontend/carry.py`), as far as their tokens agree.
  The numbers stay in the tensors they came in, the layers of one read in one
  (`Capture`): the tables point into them, and a tensor is used, dropped and
  counted at once.
* **A read fills only what it refers to**, and of that only what is blank
  (`Filing.blank` → `State.fetch` → the wire reads). There is no read-ahead.
* **A run for blank entries ends at the last token and the deepest layer they
  depend on** (`State.tokens_needed`, `deepest_layer`): the rectangular rule
  read backwards, since a unit at token T, layer L depends on tokens ≤ T and
  layers ≤ L alone. Edits deeper than that are not sent. Runs whose results are
  not filed (on an autograd graph, with a trained edit value, monitored) keep
  every token. Each backend ends its forward itself: the torch backend leaves
  it (`Forward.stop_after`), a serving engine's later layers hand on what the
  last one needed returned (`serving/hooks.Passable`).
* **What an edit's value reads is asked for only when the edited state runs**
  (`Executor._settle`, backwards through the plan's stages).
* **A call costs nothing for the prompts it does not involve**: the compiler
  looks prompts up by id (`Model._prompts` is a view of the live ones).
* **Lifetime and size.** Entries go with their prompt (`Filing.forget` →
  `Store.drop`; a vector a clone also points at goes with the last of them),
  and by least recent use over `cache_bytes`. Not kept at all: what a differentiable
  or parametric state returns (it belongs to one autograd graph).
* **Reads a `set` decides** are filed without a run (`resolve.decided`,
  `Executor._decide`): the model holds the set value there whatever came before.

## 5. Backends

| | serving engine (SGLang, vLLM) | torch | reference |
|---|---|---|---|
| purpose | throughput | gradients | correctness oracle |
| batching | continuous | padded, length-bucketed | one request |
| edits | in place, fused stream path | out of place (autograd-safe) | in place |
| generation | yes | no-grad batched decode | greedy loop |
| reads | pinned host, async | graph-connected tensors | host |

**Serving engines.** A wire program runs inside the engine's own forward
passes, batched with ordinary traffic. What does not depend on the engine is
written once, in `witt/backends/serving/`:

| file | what | where it runs |
|---|---|---|
| `client.py` | validate, bundle, split off next-token logprobs, take results | client |
| `store.py` | the `/dev/shm` data plane: one bundle per call, files of rows that are used again | both |
| `runtime.py` | load programs, plan each forward, run site work, move captures to the host and the store | engine workers |
| `forward.py` | one forward's plan (plain integers) and the in-place kernels | engine workers |
| `hooks.py` | PyTorch hooks on the modules `core/arch.py` anchors; the residual join | engine workers |
| `graph.py` | decode graphs with edits and reads in them, recorded while the engine serves | engine workers |

An engine adapter supplies only what differs by engine:

| | SGLang (`sglang/`) | vLLM (`vllm/`) |
|---|---|---|
| installed by | entry point `sglang.srt.plugins` | `worker_extension_cls` + one RPC |
| witt id carried in | the request id (`rid`) | `SamplingParams.extra_args` |
| forward layout | `ForwardBatch` (extend/decode lens) | `InputBatch` (`query_start_loc`, `num_computed_tokens`) |
| residual stream | stage boundaries; else fused add+norm | fused add+norm; else explicit adds |
| leaving graphs | `can_run_graph` gates | `need_eager`, `skip_compiled` |
| recording a graph | one more variant (`capture_one_shape`) | one more descriptor (`ModelCudaGraphManager.capture`) |
| results return | `meta_info["witt"]` at finish | `collective_rpc("witt_take")` after `generate` |
| memory release | memory saver | sleep mode |

**Torch backend.** Autograd forbids editing a tensor that something saved for
backward, so edits are out of place: hooks return new tensors. A stream edit
inside a layer (`resid_mid`) has no module boundary that returns the stream,
so it is applied through the component instead, as
`component' = op(residual + component) − residual`. This is the same
algebra the SGLang runtime uses on `(contribution, residual)`.

## 6. Efficiency targets

* **Compute.** One forward per state; every state of a stage in one batched call.
  Then:
  * a decode step with nothing to edit or read is the engine's own, compiled
    and in its CUDA graph; one with work is in a graph of witt's that holds its
    arithmetic: every kind of edit, reads, any module (`serving/graph.py`);
  * the torch backend batches by length bucket, runs under `inference_mode`
    when no grad is needed, and supports per-layer gradient checkpointing.
* **Memory.**
  * Captures leave the GPU once per forward. Transforms shrink them before
    they leave: a projection onto k directions is d/k smaller.
  * Session capture memory is bounded.
  * `witt.collect` streams to disk shards.
  * On one GPU, the engine can release its memory while torch replays
    (SGLang's memory saver, vLLM's sleep mode).

## 7. Roadmap (each phase ends green on the full family matrix)

1. **Restructure** into `witt/` layers. Same tests pass.
2. **Frontend**: Model, Prompt/Chat/PromptGroup, lazy tensors, compute, generation.
   Acceptance: every example in this document runs on both backends.
3. **Torch backend + gradients**: matches the oracle within bf16 and fp32
   bounds. `grad` matches finite differences. Attribution patching and a
   steering vector trained end to end.
4. **Outputs and transforms**: logits site; project/gather/logprob/topk on both
   backends; D2H bytes measured.
5. **Research library**: patching sweeps, attribution, rollout/replay
   training, `collect`. Each comes with an example and a benchmark.
6. **Performance**: profile and optimize hot paths; decode graphs with the
   edits and reads in them; memory release/resume for rollout+replay on one GPU.
7. **Scale**: tensor parallelism on the SGLang backend.

Status (2026-10-26): phases 1–7 are built; GPU verification of the latest
round is in docs/sglang-integration.md §8. Beyond the plan, added while
optimizing for the research workloads:

* reads: SAE features, logit and tuned lens (chained into any reduction),
  top-k, attention patterns (torch-served, routed by the compiler);
* edits: SAE feature clamping, low-rank activation-dependent interventions
  (differentiable);
* memory: per-layer gradient checkpointing (automatic when a batch would fill
  the GPU); engine-side read groups shared across requests;
* methods: path patching;
* sampling: top-p / top-k;
* decode graphs with edits and reads in them, for every kind of edit and every
  family, recorded while the engine serves (2026-12-24; before that, adds and
  reads at sites named at the start);
* continuous thoughts (`latent=k`): the model's own states fed back as inputs
  in every backend, recorded and replayed as constants;
* attention knockout (`block`);
* gradients through continuous thoughts (`logprob(through_thoughts=True)`): the
  torch backend cuts a prefill at fed positions and runs them in sequence, the
  fed states kept on the autograd graph.

Next:

1. **Many-variant sweeps on the engine.** SGLang spends ~0.7 ms per plain
   request in scheduling and IPC, so sweeps of short prompts run faster on the
   torch engine today. Sending variants that share a prefix as one request
   with variant-specific suffixes would amortize it.

## 8. Extending

Each concept is defined in one place; extending means adding to that place and
to the layers that carry it. (`tutorial/` walks through each of these recipes
as an assignment: A05 an edit, A06 a read reduction, A08 a sampling parameter,
A11 the engines.) Every change ends with the suites green on every
family (CPU: `scripts/cpu_families.sh`; GPU: `scripts/test_families.sh`).

**An edit kind.**
1. `witt/edits.py`: one `Kind` entry in `KIND` (its value: rows, a basis, a
   packed matrix, a mask; whether its change depends on the activation; the
   one module it may edit, if any). `KINDS`, `ROW_VALUED`, `DEPENDENT`,
   `BASIS_VALUED`, `ONLY_ON` and `ir.PATCH_OPS` follow from it. Then its
   arithmetic: in `apply`, or in `delta` for a dependent kind; and, unless its
   value kind is checked already (rows and bases are), its shape in
   `value_problem`. Its formula goes in `tests/test_runtime_cpu.py`'s
   `_reference`, which tests every row-editing kind against it.
2. The frontend method that records it: an in-place method of
   `ActivationRef` (`witt/frontend/ref.py`), named with a trailing underscore,
   calling `self._edit(kind, value)`; edit-only places take it too. Groups apply an edit to
   every member, so they need nothing unless the value differs per member
   (`address.block`). A basis-valued kind is orthonormalized by the compiler
   and sent as a constant, like `project_out`'s.
3. Backends: the torch and reference backends call `edits.apply` and need
   nothing more. The serving engines' kernels (`backends/serving/forward.py`)
   treat a `DEPENDENT` kind generically; anything else needs a branch in
   `apply_plain` and `apply_stream` (the stream is `c + r`: edit `c` only,
   unless the edit replaces the stream, as `set` does).
4. Tests: `tests/test_runtime_cpu.py` (the engine kernels against a
   definition), a frontend test, and a wire op in the engine/torch oracle
   comparisons.

**A read reduction.** `witt/transforms.py`: a constructor, `width`, `check`
(and `site_problem` if it only reads some sites), and `apply`, which the
serving engines and the torch backend use. A reduction of the next-token
distribution joins `OF_LOGITS` (it then reads logits whole and has width 1:
no branches of its own); one that scores the token after each row also joins
`NEEDS_NEXT_TOKEN` (the backends then supply that token, and refuse where
they cannot). Then the front end (`witt/frontend/pushdown.py`): a rule in
`_RULES` when torch has a spelling for it (the rule must return exactly what
the torch call would: add its case to
`tests/test_tensor.py::test_reductions_run_on_the_device_and_agree_with_torch`),
else a method of `ActivationRef`, as `lens` and `next_logprob` are. A rule
written with `_each` covers groups.

**A site.** `witt/core/sites.py` (`MODULES`, `feature_dim`, `missing`), then
its anchor in `witt/core/arch.py` for transformers, SGLang and vLLM. The torch
backend hooks every layout site at its anchor except the structural ones it
reaches through the layer (`_STRUCTURAL` in `backends/torch/__init__.py`); the
serving runtime binds every table anchor. A site no engine kernel forms (like
`attn_pattern`) goes into `TORCH_ONLY_MODULES`; the compiler routes it to the
torch backend.

**A model family.** Stage-boundary models in SGLang, and fused add+norm
models in vLLM (`VLLM_DEFAULT`), need nothing. Otherwise a `Layout` in
`witt/core/arch.py`; if its config names layer kinds, MoE layers or head sizes
differently, `ModelSpec.from_hf_config`; then a tiny checkpoint in
`scripts/make_tiny.py` and a run of the suites on it (both engines:
`WITT_SERVING=sglang|vllm scripts/test_families.sh`).

**A serving engine.** A package under `witt/backends/` with two halves:
1. the client: a backend class whose `execute` calls `serving.client.prepare`,
   writes the bundle to the store, submits each request carrying its witt id
   and a unique prefix-cache salt, with exactly `max_new_tokens` generated
   (up to one of the request's `stop` ids, which is returned too; no other
   early end), and waits for them inside `serving.client.Arrivals`, which takes
   the rows that come meanwhile. Its `result` then turns each runtime manifest
   into a result, and `serving.client.answer_logprobs` answers next-token
   logprob reads from the engine's own logprobs;
2. in the engine's worker processes: a `serving.runtime.Runtime` subclass
   (its architecture table, `find_layers` if its layers reach the stream some
   other way, `parallel` and `gather` for tensor parallelism), and hooks that,
   around each forward that holds a witt request, take the model out of
   compiled or graph-captured paths, call `begin_forward(ids, layout)` with
   each batch slot's (first row, first position, rows), set `runtime.ctx`,
   and call `end_forward` after it; and, when requests finish,
   `finish_many((id, computed positions))`, whose manifests go back to the
   client.
3. `scripts/check_hooks.py` for the engine's internals, a `serving_backend`
   branch in `tests/conftest.py`, and the engine suites
   (`tests/test_serving.py`) green on every family.
