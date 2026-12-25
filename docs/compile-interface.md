# The compile interface: frontend edits → backend edits

The layer between the frontend (`witt/frontend/`, user guide: `docs/guide.md`)
and the backends. Three plain-data contracts and one driver:

```
frontend       ActivationRef (Prompt · Generation: its roots)   witt/frontend/
   │  lowers to
IR             Prompt · Patch · Region · Read · Value · Run       witt/ir.py
   │  plan()   states, stages, backend kind, captures             witt/compile.py
Plan
   │  lower()  once a state's dependencies have run               witt/compile.py
Wire program   canonical sites · absolute positions · tensors     witt/wire.py
   │
backends       sglang (engine) · torch (gradients) · reference (oracle)
```

`Executor` (`witt/execute.py`) runs a plan stage by stage on the two kinds of
backend and returns the frontend's values.

## 1. The IR

| frontend concept | IR |
|---|---|
| a prompt and its patch list (version = patches) | `Prompt(id, input_ids, patches, extends=None)` |
| `prompt[tokens][layers][module]` | `Region(prompt, tokens, layers, module, cols=None)` |
| token / layer selector | `Index(i)` · `Slice(start, stop)` · `Items([...])` |
| a snapshot read | `Read(region, version, run=None, transform=None, grad=False)` |
| the lazy graph (each `ActivationRef` with a value holds its node) | `Value`: `Const(tensor, version)` · `Read` · `Apply(fn, args, kwargs)` |
| a write | `Patch(region, op, value, scale)`: `op` is an edit kind of `witt/edits.py` (all but `feedback`) |
| a generation | `Run(prompt, version, max_new_tokens, *, id, sampling, latent, latent_from)`; `sampling` is one `ir.Sampling(temperature, top_p, top_k, seed)`, carried unchanged to `BackendRequest.sampling` |
| a replay | a `Prompt` with `extends=Run`: the run's prompt + its generated tokens |

* **Selectors.** Token positions are absolute; negatives count from the end of the
  prompt; `Slice(start, None)` is open-ended and covers generated positions. A
  value has shape `(token?, layer?, d)`, a scalar selector dropping its axis.
* **Reads.** `run` names the generation a read of generated positions comes
  from (None: prompt positions of the version's shared state). `transform`
  (`witt/transforms.py`) reduces on the device. `grad` asks for a probe.
* **Runs.** A named run is one sample: executed once per session, then fixed.
  Its length is exactly `max_new_tokens`, so a replay's length is known before
  the run executes.

## 2. `plan()` — what has to run

```python
plan(prompts, wants, runs, spec, known_runs=()) -> Plan
```

* **States** are keyed `(prompt, version, run)`. Every read names one; every
  `Run` in `runs` executes; named runs in `known_runs` execute only when read.
* **Dependencies**: a state depends on every state its patch values read, and a
  replay on the generation it extends. Reads snapshot existing versions, so the
  graph is acyclic by construction (checked anyway).
* **Stages** are topological levels: every state of a stage is independent.
* **Differentiability**, in stage order: a state is *parametric* when a patch
  value requires grad (a constant that does, or a read of a parametric state):
  its result follows a tensor the caller trains. It is *differentiable* when it
  is parametric, serves a grad read or reads a differentiable state, and grad
  mode is on (`plan(differentiable=)`: off under `torch.no_grad()`). A
  generation never is (its values are detached: a rollout); its gradients come
  from a replay.
* **Backend**: differentiable states, states reading a site only the torch
  backend serves (`attn_pattern`, `TORCH_ONLY_MODULES`) and replays through
  continuous thoughts run on the torch backend (`State.on_torch`); the rest on
  the forward backend. A gradient read of a generation's own positions is
  refused: a sample is not differentiable, its replay is.
* **Captures**: reads of one state at one canonical site with the same feature
  slice, transform and grad flag are unioned into one capture. A read of several
  layers is a capture at each of them (`capture_keys`).
* **Merging**: a prompt-only state that runs on the forward backend is served
  by a generation of the same prompt version (`Plan.alias`), which computes
  those positions anyway. (An attention pattern is as wide as its run's
  positions, so states reading one are never merged.)
* **Validation**, before anything runs: sites exist on the model and layer
  (`ModelSpec.missing`), feature slices and transforms fit, constant values
  broadcast, and every read lies within the positions its state computes
  (`[0, P + max(n, 1) − 1)`; the last generated token is never fed back).

`Plan.describe()` prints the plan.

## 3. `lower()` — one state as a wire program

* **Canonical sites**: `resid_pre[0] → embed[0]`, `resid_pre[L] → resid_post[L−1]`;
  patch (version) order is preserved through the aliasing.
* **Values** are evaluated (materializing their reads), broadcast to the region's
  `(token?, layer?, d)` shape and split per layer; a value constant along tokens
  is sent once as `(d,)`. Differentiable values stay on the autograd graph;
  everything else is detached.
* **Latent runs**: a generation with `latent=k` gets a `feedback` op on
  `embed[0]` over its first k generated positions, and a read of the source at
  the positions before them (`LATENT_READ`). The executor keeps those fed
  states; replaying the run (new reads of a kept sample, or a prompt that
  `extends` it) sets them as constants instead. A prompt that extends a latent
  run with `through_latent` keeps the `feedback` op live; it runs on the torch
  backend, which cuts the prefill at the fed positions and runs them in order.
* **Ops**: `project_out` directions are orthonormalized (SVD) into a `(k, d)`
  basis of their span (dependent directions dropped); feature edits carry the SAE editor pack `(k, 2d + 3)` from `witt.sae`
  (encoder rows, decoder rows, folded bias, threshold, argument); a `lowrank`
  edit its `(r, 2d + 1)` pack. A value keeps its autograd graph when the state
  is differentiable; otherwise it is a constant, detached once per stage, so
  programs that share a value (a group's SAE pack or low-rank parameters) share
  one tensor: one upload and one op group on the engine.
* **Lowering is incremental**: a plain state (no feedback, nothing on an
  autograd graph, tensor values) is lowered from the newest state lowered
  before it and the patches added since (`Prompt.lowered`), so a loop of edits
  and reads lowers each patch once; a patch is validated once (`Mark.checked`).
* **Reads** (`lower_reads`): the captures of one module at the same tokens, slice
  and transform go out as one read of several layers, however many there are. A
  run then returns one tensor for them, which is kept as it is.
* **Resolving** (`witt/resolve.py`, applied by `lower_ops`): the ops of one
  state, in fewer steps that do the same. An op hidden behind a later whole
  `set` of the same positions is dropped; `set`, `put`, `add`, `scale` and
  `mul` at one site and feature slice compose into one `a·x + b`, and the
  features a `put` leaves set, per group of positions with the
  same trace; single-position writes are stacked into one. Ops of other kinds
  stay as steps, in order. A run of ops is replaced only when that takes fewer
  steps, and a site with one op keeps its tensor objects. The patches are not
  touched: every version is resolved from its own.

## 4. The wire format — what a backend executes

```python
Positions.range(start, stop=None) · Positions.list([...])
WireOp(layer, module, positions, kind, value=None, scale=1.0, cols=None, source=None)
    kind: one of witt.edits.KIND: set | put | add | scale | mul | project_out | feature_set |
          feature_scale | lowrank | clamp | add_normed | route | block | feedback
WireRead(name, layer, module, positions, cols=None, transform=None, grad=False, live=False)
    layer: one, or several as a tuple
WireProgram(ops, reads, spec)
WireResult(reads={name: (positions, data)}, probes={name: zero probe})
    data: (positions, width); of a read of several layers (layers, positions, width)
```

Semantics every backend implements identically:

1. Ops at one site apply in list order (later wins where they overlap).
2. At a site, ops apply before reads.
3. Across sites, execution order: an upstream edit is visible downstream.
4. A `set` on a residual-stream site (`embed`, `resid_mid`, `resid_post`)
   replaces the whole stream.
5. Exactly `max_new_tokens` tokens are generated, or fewer when one of the
   request's `stop` ids is: that token is then the last. Without `stop` there is
   no early end, at EOS neither.
6. Captures cover the requested positions within the computed range, ascending.
7. `cols` then `transform` apply to a capture on the device; `logits` is
   read-only; a `next_logprob` read at position *p* scores the token at *p+1*
   (NaN where none was computed). A `lens` transform reads a residual-stream
   site whole as logits (final norm, LM head, soft-capping), optionally after a
   translator, then applies its `then` transform.
8. What each op does is defined once, in `witt/edits.py`; the SGLang runtime
   applies the same definition in place on its fused residual path (tested
   against it). A feature edit at a site with value *x* adds `(f' − f)·W_dec[features]`,
   with *f* the features' activations at *x*; a `lowrank` edit adds
   `(x·A + b)·B` from its `(r, 2d + 1)` pack `[Aᵀ | b | B]`. On a
   residual-stream site *x* is the whole stream. A `block` on `attn_pattern`
   (an `(H, keys)` mask by head and key position, valid for any run length)
   masks those edges before the softmax for its query positions; `block` edits
   nothing else, and nothing else edits `attn_pattern`. A `feedback` op on
   `embed[0]` sets each of its positions *p* to its `source` site's value at
   *p − 1* while generating (latent steps).
9. A `grad` read inserts a zero probe at its rows: the gradient of anything
   downstream with respect to the probe is the gradient with respect to the site.
    A gradient read has one layer. A backend may also take a program with a read
    for each layer (`WireProgram.by_layer`) and put the results together
    (`together`), as the torch backend and the oracle do.
10. A `live` read is also handed over while the request runs:
    `execute(requests, on_rows)` calls `on_rows(i, {name: (positions, rows),
    TOKENS: (positions, input token ids)})` with the rows of request *i*'s
    forwards (one, or several already done), in forward order, as soon as they
    are on the host, and before `execute` returns. `TOKENS` holds the input
    token of *every* position the request computed in those forwards, prompt
    included, whether or not a live read has a row there: a monitor knows
    every token generated so far. A live read takes no gradient and is not a
    `next_logprob` (that token is sampled after the forward).

`wire.validate(program, spec)` enforces all of this before a backend runs.

## 5. The executor

```python
ex = Executor(spec, forward=engine_backend, torch=torch_backend)
out = ex.evaluate(prompts, wants, runs, known_runs, live=None)
out.values, out.outputs, out.plan, out.timings, out.gradients(f, reads)
```

Per stage, states with `State.on_torch` (differentiable ones, those reading a
site only the torch backend serves, and replays through continuous thoughts)
go to the torch backend and the rest to the forward backend: one batched call
each. The executor also reads results back into the frontend's shapes
(`materialize`). Reuse:

* what a state that is neither differentiable nor parametric returns is kept
  in the store (`witt/store.py`), bounded in bytes (least recently used first
  out, evicted between calls, never while a plan still needs it). Before a
  state runs, the executor asks the store which of the entries the plan reads
  are blank, and the program's reads are exactly those (`State.fetch`,
  `lower_reads`); a state with nothing blank is not executed. Entries are
  filed by the rectangular rule (`witt/sheet.py`), so an edit blanks only the
  tokens at and after its first token, at its layer and above, and a clone
  finds what its prompt kept;
* a state that runs for blank entries is sent only what they depend on: the edits
  up to the deepest layer read (`State.deepest_layer`), and the input tokens
  up to the last one read (`State.tokens_needed`); all of them for an
  attention pattern (as wide as the run) and on a model whose rotary
  frequencies depend on the input's length (`ModelSpec.rope_by_length`);
* an entry a `set` decides is filed without a run (`resolve.decided`);
* a named generation runs once; new reads of it later are served by replaying
  its own tokens as a prefill, which computes the same positions;
* differentiable results belong to one autograd graph and are never cached;
  nor are a parametric state's (the parameter may have been stepped since);
* a `Const` remembers the in-place version of its tensor when it was recorded;
  evaluating it after the tensor was modified in place is an error (the value
  the caller wrote is gone), unless the tensor requires grad (a parameter);
* `live` (`LiveReads`, a monitor's) names, per state, captures lowered as live
  reads and where each forward's rows go; a monitored state always runs (a
  kept sample replays as a prefill), so its rows flow again;
* a prompt dropped by the frontend takes its cached captures with it.

## 6. Worked example

The frontend (what a user writes):

```python
p = m.prompt("The Eiffel Tower is in the city of")
q = m.prompt("The Colosseum is in the city of")
diff = [i for i, (a, b) in enumerate(zip(p.token_ids, q.token_ids)) if a != b]
p[diff][:14].resid_post = q[diff][:14].resid_post
gen = p.generate(4)
witt.compute(p[-1].logits[[paris, rome]], gen[:][20].resid_post)
```

lowers to this IR and plan:

```
q@v0          captures resid_post[0..13] at diff
p@v1#g        patch: set resid_post[0..13] at diff from q@v0; 4 new tokens;
              captures logits[last]~gather, resid_post[20] at generated positions
              (the prompt-only logits read rides along with the generation)
```

Stage 0 runs `q`; stage 1 lowers `p`'s patch with `q`'s captured values and runs
the generation, all in one engine call per stage.
