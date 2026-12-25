# Answer key (instructors)

Short model answers to each assignment's questions. Grade the reasoning: an
answer that points at a different but correct line of code is right.

## A00

1. *Latent reasoning*: reads and edits at generated positions, at engine speed
   and batch scale. *Latent RL*: gradients of log-probabilities with respect
   to intervention parameters, on top of engine-speed rollouts. *Circuits*:
   many patched variants per experiment, and gradients with respect to
   activations.
2. Two stages, two states: `q@v0` (stage 0: its `resid_post[2]` is the value of
   `p`'s patch), then `p@v1#g…` (the generation). `p[-1].logits` reads
   `p@v1`'s prompt positions, which the generation of the same version computes
   anyway, so `_ride_along` merges that read into it.
3. `compile.token_positions` (called by `_add_capture` and `_lower_patch`)
   resolves −1 against the prompt's length. A backend maps positions onto rows
   of layouts it alone knows: padded batches, prefill chunks, decode steps. If
   positions stayed relative, every backend would have to know what they are
   relative to and re-implement the same rule. Absolute positions keep the
   wire plain data with one meaning.
4. `witt.load` (`witt/loading.py`) opens the backends (`backends.open_backends`)
   and passes them to `Model`, whose `__init__` makes `Executor(spec, forward, grad)`.
   `Model._evaluate` calls `executor.evaluate(...)` with IR objects: `ir.Prompt`s,
   IR values (each ref's `_node`), `ir.Run`s. The executor talks to backends
   through `BackendRequest`s that carry wire programs. So loading.py is the one
   module that knows both sides; the front end imports no backend, and nothing
   past the executor sees a front-end object.
5. Results flow into ordinary PyTorch code (losses, optimizers, plotting,
   other libraries); a lazy type there (the ref itself, or a tensor subclass)
   would carry lazy behaviour and `__torch_function__` overhead into every one
   of those operations. Only the handle (`witt.ActivationRef`) is lazy; a
   computed value is a plain tensor.

## A01

1. One point in the computation must be implemented once. With both aliases
   hooked, edits written through each would run in two hooks in an
   order nobody chose, and a read through one could miss an edit made through
   the other. Canonicalizing keeps the patch order and gives each backend one
   site to implement.
2. `lru_cache`: the function is pure, and sweeps resolve the same few
   selectors thousands of times. No duplicates: a repeated position would
   need two value rows for one position (which wins?), and wire positions must
   be unique. To repeat a row, index the computed value instead.
3. For a prompt, `compile.token_positions` (`absolute`: `i + prompt_len`); a
   generation resolves its own (`Generation._token_selector`: `g[-1]` is its last
   computed position, `P + n − 1`). The run's end is unknown until it runs, and
   one prompt read can be served by different runs (ride-along), so `p[-1]` must
   mean the same token whatever follows.
4. A missing site fails at the address with a reason. An empty tensor would
   let shapes and reductions continue silently ("a loud type error beats a
   silently wrong reduction", design record §2).
5. `ir.sel` did `Items(key.flatten().tolist())`: `True`/`False` became 1/0. The
   result had a plausible shape and no error, so the science was wrong
   without anyone noticing.

## A02

1. The two never apply at the same depth. `p`, `p[3]`, `p[3][5]` and
   `p[3][5].resid_post` are one type, and `ActivationRef.__getitem__` decides
   by what the ref holds: `self._meta is None and self._why is None` is an
   address (no module yet), and `[]` binds its next axis (`address.bind`:
   `Root._bind` for tokens, `address.bind_next` for layers, then the module);
   anything else has its module bound (or is a computed value), and `[]`
   indexes it (`_getitem`; of a place, a key that names tokens, layers, heads
   or a run of features gives a narrower place, `address.view`). In a tuple
   key `bind` switches over by the same test, component by component:
   `p[3, 5, "attn_z", 2]` is head 2. A partly bound address has no value to
   index because there is no single tensor there: modules differ in trailing
   shape (`resid_post` is `(d,)`, `attn_z` `(heads, head_dim)`), and padding
   them was rejected (design record §2). Using one as a tensor is a
   `TypeError` (`_no_value`: "names no module yet").
2. No: `Root._bind` makes `address_at(Location(self, self._snapshot(), ...))`,
   the version at the first narrowing; `bind_next` copies it (`pre.version`),
   and the place's `Location.read` uses that version. After `h += v`, yes:
   `address.edit` writes the patch and
   `advance` moves `h` (and every view in its family) to the root's newest
   version. An edit made through another handle never moves `h`. (An in-place
   change through `h` that needs the numbers there, `h.clamp_(...)`, reads the
   prompt as it is now all the same, as of memory: `address.current`.)
3. `t = p[1][2]`; `x = t.__getattr__("resid_post")` (`address.module` →
   `t._bind` → `bind_next` → `place`: a ref of depth 3, with a `Location` in
   `_loc`); `x.__iadd__(v)` (`add_` → `_apply_inplace` → `inplace.change` →
   `address.write`: one patch, `x` advanced, returns `x`);
   `t.__setattr__("resid_post", x)` → `address.assign(address.module(t,
   "resid_post"), x)`, where `handed_back(x, place)` sees the same place, just
   changed in place through `x` (`x._wrote` is the prompt's version now): this
   is the assignment Python adds to every `+=`, and the edit is already made.
   Without that test the line would also record `set(x)`. The place alone does
   not decide it: `p[1][2].resid_post = p[1][2].resid_post`, with no in-place
   operation before it, is a set like any other. It holds what is there, also
   when a lower layer is edited later.
4. `torch.tensor(h)` and `torch.as_tensor(h)` ask `h.__dlpack_device__()` and
   then `h.__dlpack__()`; `np.asarray(h)` calls `h.__array__()`. `h` is not a
   `torch.Tensor`, so these constructors see an arbitrary object and look for
   an exchange protocol; `__torch_function__` is only consulted by functions
   that take tensors. Each method computes the value (`_export` → `_force`)
   and hands over the plain tensor (of an activation, a copy). Without
   `__dlpack__`, torch falls back to reading `h` as a sequence (`len`,
   indexing), reaches its 0-d elements and fails with `TypeError: len() of a
   0-d tensor` (the reason `torch.tensor([a, b])` of two scalar refs fails:
   use `torch.stack`). Without `__array__`, numpy does not fail: it returns
   an object array of 0-d refs, which is worse. `nn.Parameter(h)` and an
   optimizer ask for the type itself (`Parameter` requires
   `h.detach().requires_grad_()` to be of `h`'s type, and a ref's
   `requires_grad_` returns the plain leaf tensor; the optimizer checks
   `isinstance(p, torch.Tensor)`): give them `h.cpu()`, or
   `h.detach().clone().requires_grad_()` for a trainable copy. That is the
   price of a type of witt's own (design record §6a, "what a plain type
   cannot do"), paid so that the hierarchy is one type.
5. The last token is sampled from the logits at position P + n − 2 and never
   fed back, so no forward computes position P + n − 1. Positions with
   activations: P … P + n − 2, that is n − 1 of them.

`words.find` works on characters because the same words are other tokens in
another place: "Paris" at the start of a text, " Paris" after a space, and in
"(Paris)" perhaps one token with a bracket. A search among token ids would miss
those, and could not say which token a part of a word is in.

## A03

1. A version is a different computation: a different patch set. States are
   immutable and cached by key. Sharing a state across versions would apply
   the wrong patches to one of the reads.
2. A patch value can only read versions that exist when it is written, so
   dependencies point back in time and a cycle is impossible through the
   front end. The check stays because the IR can be built without the front end
   (in tests, or by any other client of `plan`), because `plan()` re-runs
   `_stages` after merges (`_ride_along`, deduplication) have rewritten
   dependencies, and because bugs happen: a cycle named whole beats a hang or a
   wrong order. (`_stages` walks with an explicit stack, so a chain of thousands
   of relayed prompts plans without recursion.)
3. `gen.logprob()`: a `_Replay` prompt with `extends=run`, made of the prompt's
   tokens, the generated tokens and the same patches, teacher-forced and
   prompt-only, so it can be differentiable on the torch backend. The
   executor's `_request` appends the run's `output_ids` for `extends`.
4. One forward: the generation computes every prompt position anyway. An
   attention pattern is as wide as its run's key positions, so a prompt-only
   pattern and one from a generation have different widths. Such states also
   run on the torch backend, where merging would drag the generation with them.
5. The last generated token is sampled, never fed back (`wire.computed_limit`).

## A04

1. It runs per op and read per request per forward, on the CPU, in the
   engine's hot path: integers cost nanoseconds, and tensors cost
   allocations, kernel launches and possible host-device syncs. Tensors are
   built once per group, when needed (`ranges_index`).
2. Value rows follow the order the positions were given in. `v0` is the value
   row of a run's first position, so rows `lo..hi` take value rows
   `v0..v0 + (hi − lo)`.
3. Bytes: n× less to serialize, store and upload. Kernel work: a `(d,)` row is
   broadcast by the slice kernel, and no `(n, d)` value is materialized. It
   also lets a recorded graph hold one vector per request whatever the
   prompt's length, and lets requests share a value:
   `_split` returns views of the patch's value (no copy), so one steering
   vector patched into a thousand prompts reaches the wire as one tensor and
   `packing` stores it once.
4. When the engine retracts or preempts a running request under memory
   pressure and recomputes its prefix later; and in the executor, when a kept
   sample is run again as a prefill for a monitor (the store then keeps the
   row it already had, `Store.fill`).
5. Ops before reads lets you read an edit's own effect at the site: set a
   stream and read it back exactly, clamp SAE features and read them, ablate a
   head and read `attn_z`. Reads first would make a site's edits invisible
   at that site, so "steer, then read the steered state there" would be
   impossible. And canonicalization needs it: `resid_pre[l+1]` *is*
   `resid_post[l]`, so with reads first, an edit of `resid_post[l]` could not be
   read under either name.

6. For example, at one site: `add u` on features 0-3 of token 2; `project_out`
   a direction that mixes features 2 and 5, on token 2, whole; `set` features
   0-3 of token 2. The projection read feature 2 (already changed by the add)
   into feature 5, which the later slice `set` does not overwrite. Dropping
   the add would change feature 5. A whole `set` overwrites every feature of
   the unit, so nothing computed from the hidden op there survives it.
7. For an activation that is not finite: `0 · inf` and `0 · nan` are `nan`,
   and `nan + v` is `nan`, where a `set` gives `v`. The resolver keeps the
   scale and the add as two steps, and `decided` does not name such a unit.

Part 2 (one write for the same value):

* After the loop over the groups, `sets` and `adds` are lists of writes over
  disjoint tokens: join there, before `_stack` (which would otherwise stack
  the single-token ones with a copy of the row each). The early return for
  "no two ops overlap, fewer than two single tokens" comes before it and must
  not fire when two of the run's values share memory. The guard at the end
  (replace the run only when that takes fewer steps) stays.
* `_split` broadcasts each patch's value to its region, so two patches given
  one vector hold two tensor objects that view the same memory: `id()` would
  never match. `packing.memory_key` (storage pointer, offset, shape, stride,
  dtype, device) is the test the wire already uses to store such a tensor
  once. Equal numbers in different memory would need the contents compared,
  O(d) per pair, for a case that is rare.
* A list of positions with an open end. So an open-ended range joins only when
  the union is one range (`[0, 3)` and `[3, ∞)`), and stays apart from a
  token that does not touch it.

## A05

1. bf16 keeps 8 bits of mantissa: each element is rounded to 2⁻⁸ of its own
   magnitude. Where a residual stream's elements are large (a few, often in
   the tens to hundreds, in mid layers), a small edit to them loses most of its
   bits in a bf16 add, and dependent edits (a projection: a dot product over
   the whole row, then a subtraction) lose more. fp32 arithmetic with one rounding at the end is
   accurate, and it is the same on every backend.
2. The engine's fused kernel computes `S = c + r` in fp32. For `set`, `S` must
   equal the target exactly, which `c = target, r = 0` gives (a `put` does that
   at the features it names, and leaves both parts of the others alone). For
   `scale` and `mul`, `s·S = s·c + s·r`. Every other edit adds a change Δ
   computed from `c + r`, which can go entirely into `c`, leaving the engine's
   residual buffer as is (the fused path keeps working).
3. "Dependent": the change depends on the activation edited, `x' = x +
   delta(kind, x, matrix)`. The kernels call `edits.delta` generically
   (`_plus_delta`). One packed fp32 matrix per op means one uploaded tensor,
   shared across requests (an op group keyed by its id), and no per-kind
   layout in the kernels.
4. `logits`: an edit there changes only sampling, not the model's computation,
   and the engine's sampler owns that path. `attn_pattern`: fused kernels never
   form it, and the only well-defined edit, removing edges with the softmax
   renormalizing, is done through the mask (`block`). Writing probabilities
   would break normalization.
5. Both backends call `edits.apply`, so a wrong formula is wrong in both, and
   they agree. Formula tests catch it (`tests/tutorial/test_a05_edits.py`; the
   `_reference` in `tests/test_runtime_cpu.py` restates the definitions).

## A06

1. Everything after the reduction. The forward's activations, and the (rows, d)
   gather the transform reads, are full width on the GPU; the transform runs
   right after that gather, so the stash of captures in GPU memory, the
   device-to-host copy (one per dtype and width), host memory, the store and
   the executor's cache hold only reduced rows.
2. One packed row means one tensor and one copy. fp32 integers are exact up to
   2²⁴ = 16,777,216, which covers any vocabulary.
3. The lens applies the final norm (it normalizes the whole vector) and the
   unembedding to a residual-stream state. A slice is not a state, and a norm
   over part of it means nothing.
4. The torch backend marks the next id `SAMPLED`, defers those reads
   (`Forward.deferred`) and scores them in `collect` once the token is sampled.
   A live read leaves at the end of the forward, before the token at p + 1 is
   sampled, so `validate` refuses it.
5. One per site per forward, and for a few rows a site, one for several sites
   (`Runtime._take`). Reads with the same slice and an equal
   `DeviceTransform` form one `ReadGroup`: one gather and one transform over
   all their rows. "Equal" compares device arguments by identity: `_upload`
   gives equal *integer* index tensors one device tensor (it compares their
   content), and float arguments are shared because they are the same object:
   `SAE.encoder` memoizes its packed matrix (`SAE._memo`), so both requests'
   transforms hold one tensor.

## A07

1. Patch lists only grow, so a version never changes, and a generation is
   sampled once. A state's results are therefore fixed forever, and what the
   store keeps for it needs no invalidation: an edit makes a new version, and
   only changes which entries the new version is filed under.
2. With the sheet's filing (`Filing.keep_sample`: `output_ids`, and `fed` for
   latent runs), kept while the prompt lives. New reads replay it as a prefill
   of its own tokens (`_request`: `ids + output_ids[:-1]`, no new tokens).
   That gives the same positions, never resampled.
3. They belong to one autograd graph, built from the patch values as they
   were. Reusing them would backpropagate through a stale or freed graph, and
   after an optimizer step the parameters (the same tensor objects) hold new
   values, so the kept values are wrong even if they look equal.
4. A running plan reads the entries of earlier stages (patch values) and,
   at the end, the wants. Dropping them mid-plan leaves `_reader` with nothing
   to read: "not computed" errors, or a re-run that breaks the one-plan
   guarantee.
5. Engine reads arrive on the host, while the torch backend's differentiable
   reads stay on its GPU, on the graph. An expression mixing them (a loss
   comparing engine and replay values) meets on the GPU. User constants are
   on the CPU too.
6. The edit reaches the tokens >= 5 at the layers >= 3 (the rectangular rule,
   `Sheet.filed`). Entries at earlier tokens, and at lower layers, are still
   at the time they were kept for, so the edited prompt finds them; those
   inside the rectangle now have the new edit's time, for which nothing is
   kept yet. A clone has tables of its own: `Filing.copy` gives it its
   parent's index (the same vectors, no copy), and from then on each adds to
   its own. Every prompt has a number of its own (`Sheet.__init__`), and so
   has what a generation produced (`Sheet.sequence`).
7. Only token 3 at layer 1 (`Store.blank` -> `State.fetch` -> the program's
   reads). Token 2's numbers are the entry the first read kept: the answer is
   put together from the store (`Store.read`), whichever reference asks.

## A08

1. `Forward.apply` clones the site's rows once (`_rows(x).clone()`), and every
   op writes into that clone (`_edit`: `t[rows] = ...`). Nothing saved the
   clone for backward, so in-place writes to it are legal (autograd records
   them), and later ops edit the same fresh tensor.
2. The model computes `r + c`. To make it `op(r + c)`, the component must be
   `c' = op(r + c) − r`. For `add`, `op(S) = S + v`, so `c' = c + v = op(c)`.
   Only `add` agrees: its change does not depend on the activation, so adding it
   to the component or to the stream is the same. `scale` and `mul` do not
   (`s·c ≠ s·(r + c) − r`), nor `set` and `put`, nor any dependent edit.
3. Prefill segment [s, e) of width W: row `b·W + pad_b + p − s` (W = T, s = 0
   unsegmented). Decode step: row b, the request's one new position.
4. Sampling is discrete (no gradient), and keeping every step's graph would
   cost the memory of the whole generation. Witt rolls out on the engine
   without gradients and replays the sampled tokens, teacher-forced, on the
   torch backend (`Generation.logprob`), differentiably in the patch values.
5. Flash and SDPA kernels compute `softmax(QKᵀ)V` in tiles without forming the
   probabilities. Eager attention returns them (`output[1]`) and applies an
   additive mask that `block` can extend.

## A09

1. Caught: row mapping and padding, hook placement, op/read order, the stream
   algebra, decode positions. Not caught: a wrong formula in `edits.py` or a
   shared wire helper (both sides call it). Formula tests and brute-force
   tests (`test_segments_match_brute_force`) catch those.
2. Each forward then sees the layout an engine forward sees (a prefill, then
   one-token steps), and no padding or batching code exists in which a bug
   could hide. `generate` hides its per-step forwards and caching. The oracle
   should be obviously right.
3. `reshape` may silently copy, and an in-place edit of the copy is lost: the
   oracle would silently not edit. `view` fails instead.
4. Another expert gives a completely different MLP output for that token: a
   discrete jump, not precision noise. `natural_pins` runs the oracle first,
   takes its fp32 router logits, rounds them to bf16 with the order kept
   strict, and sets them on both backends. Both then route as the fp32 model
   does (its own routing), and everything else is compared as before.
5. Real models carry activations in the hundreds, sometimes thousands. An
   absolute bound mostly measures magnitude (fp32 rounding alone is ~1e-5 at
   that scale), so the bound scales with `max |b|`.

## A10

1. `_guard` (an edit that throws fails its group's requests); `begin_forward`'s
   try around planning; `end_forward`'s try around the transfer; `_enter`
   refusing a second visit or a partial batch; `finish_many`'s tries. Each
   failure marks the request errored: it runs unmodified, and the error comes
   back in its manifest (`BackendError` on the client).
2. Building a device tensor from host data in the forward means a host-to-device
   copy from pageable memory. The CPU waits for it, so the engine loses its
   CPU/GPU overlap (and graph replay with it). The first monitor did that once
   per forward and cost 1.94× on decoding in a recorded graph.
3. A request that comes, goes or fails, and one that gets to a position where an
   edit or a read of its begins or ends (with a value for every token, that is
   every step): only positions tell when. Until then each request has the same
   row of the batch and the same work there, so the index and value tensors on
   the device hold, whatever the number of edits and reads. The positions a step
   was at are noted next to its rows, for the results.
4. One `index_select` over both requests' rows, one projection matmul, and a
   share of the forward's single device-to-host copy per (dtype, width). At
   every layer: a gather at each, and still one matmul (their rows wait for each
   other, until there are `TOGETHER`) and the one copy.
5. Retraction (SGLang, under KV-cache pressure) or preemption (vLLM): the
   request is recomputed from its prefix later.

## A11

1. vLLM's offline `LLM.generate` assigns request ids itself, and a client
   cannot choose them; even an id passed in is rewritten to `"{id}-{random}"`
   before it reaches the workers (vLLM's input processor). `SamplingParams`
   travels with the request into the worker's input batch, so `extra_args`
   reaches the runtime there. SGLang accepts the client's `rid` as is.
2. A patched request's KV entries hold edited states. Without a unique salt,
   the prefix cache could serve them to a clean request, or serve clean cached
   positions to a patched request and skip its edits there.
3. The compiler and front end: `computed_limit`, a replay's length (`Prompt.__len__`
   with `extends`), a generation's token axis and shapes, and `_check_computed`.
   All are known before anything runs.
4. In their values, nothing: only the instrumented request's entries are
   edited. (Bitwise equal in an eager step or in the same graph; between a
   compiled step and witt's graph other kernels run, which bf16 can round
   differently.) In speed, an eager step runs at eager speed for all 64: up to
   5-6× the time of a compiled step on a small model with a large batch. Only
   the first few steps of a kind are eager. In the recorded graph the edit is one more
   small kernel per place, a few percent, and it is the same for all 64.
5. The engine already computes log-probabilities on the device for sampling,
   from the same edited hidden states, and returns one number per token
   instead of a vocabulary row. "Exact" needs care: the number must be the
   model's log-probability, not the tempered distribution's that the engine
   sampled from. vLLM returns raw logprobs by default; SGLang returns the
   tempered ones unless `SGLANG_RETURN_ORIGINAL_LOGPROB=1`, which witt's SGLang
   backend sets (`test_next_logprob_during_generation_scores_the_sampled_tokens`
   checks it at temperature 0.5).

Part 2 (sampler order): min-p commutes with temperature-free top-k (its
threshold is relative to the top token's probability, which a renormalization
scales with the rest), but not with top-p: the nucleus is taken over
cumulative probabilities, which min-p's cut changes. The torch backend and
vLLM apply min-p before top-p, and agree; SGLang applies it *after* top-p (on
the renormalized nucleus), so with `min_p` and `top_p < 1` together it keeps a
different set of tokens. The test that shows it
samples many times at a temperature where the two orders keep different sets
(e.g. `min_p=0.8, top_p=0.5` on a distribution with two close top tokens) and
compares the support. The reference solution refuses `min_p` with `top_p < 1`
on SGLang rather than sample from a different distribution there. It also
refuses `min_p` on an SGLang engine in deterministic mode: that mode switches to
the pytorch sampling backend and gives every request a seed (42 when none is
set), and that backend asserts that no seed comes with min-p
(`top_k_top_p_min_p_sampling_from_probs_torch`). The assertion is raised in the
scheduler, which then sends SIGQUIT to the process that started the engine.

## A12

1. `g.token_ids[k]`, the k-th generated token (counting from 0), which is fed
   in at position P + k. The last token is never fed back, so it has no
   position with activations and no event.
2. Retraction or preemption recompute positions of a running request.
   Replaying a kept sample as a prefill is a separate run, so it does not
   count here.
3. The client's `Arrivals` thread runs `_deliver`, and the engine runs in
   its own processes. A slow callback slows only that thread: event files
   queue in the store. The engine never waits, but `execute` returns only
   after every row was delivered.
4. (a) An index tensor sent to the device every forward would be a synchronous
   copy from pageable memory. The CPU thread waited for the GPU stream, losing the
   overlap. Instead, one asynchronous copy of the input ids, with rows picked on
   the host. (b) Writing ~128 small safetensors entries per forward in the
   scheduler process would be Python time under the GIL that the scheduler
   needs. Instead, a background thread writes a few raw tensors per file. (The
   first version did both: decoding in a recorded graph took 1.94× the time.)
5. Decoding all the tokens every step is quadratic. The model may spell the
   text in more tokens than `encode(text)` gives (merges across the boundary, a
   leading space, or one character per token), so no token count derived from
   the text is safe. `_trigger` sizes the window by characters: it doubles the
   window until the text before the last token holds more than `len(text)`
   characters (an occurrence ending in the last token needs `len(text) − 1`
   before it; the margin covers a character split across the window's first
   token boundary).

## A13

1. Two calls, one per stage. Stage 0 runs the clean and corrupt prompts in
   one batched call. The clean run's captures serve every variant's patch
   value, and its own metric rides in the same state. Stage 1 runs every
   variant in one batched call. The clean run costs one forward, whatever
   T and L are.
2. A lazy metric lets every variant's value enter one plan. Calling
   `compute` inside would run each variant alone: T·L plans and backend calls
   instead of one.
3. Where the effect is nonlinear in the activation: early-layer residual
   positions, attention patterns that saturate, and LayerNorm-dominated
   sites. Compute both on the same sites and compare per site (correlation and
   largest errors).
4. Beside the store: the generation's `output_ids` are kept as its sample
   (`Filing.keep_sample`) and appended to the replay prompt's tokens (`extends`). The replay is
   teacher-forced on those ids, and a run is sampled once per session.
