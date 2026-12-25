# Wittgenstein user guide

Read, edit and differentiate the hidden states of language models, as tensors.

```python
import torch, witt

m = witt.load("Qwen/Qwen3-8B")                        # engine="torch"; or "sglang", "vllm"
p = m.prompt("The Eiffel Tower is in the city of")

h = p[-1][20].resid_post          # an activation: last token, layer 20. Used as a tensor.
print(h.shape, h.norm())          # torch.Size([4096]) tensor(87.3)
p[-1][20].resid_post += 4 * v     # an edit: in place, as on any tensor
print(p.generate(16).text)        # inference, with the edit
```

That is the interface: `witt.load`, `m.prompt`, the address `p[tokens][layers].module`,
PyTorch, and `generate`. Three rules carry everything else:

1. **An activation is used as a `torch.Tensor`.** Every torch function, method
   and operator works on it and gives what it gives on the numbers.
2. **An in-place operation on an activation edits the prompt** (`+=`, `x[3] = v`,
   `x.zero_()`), as it would edit a tensor's memory. Anything else (`x + v`,
   `x.add(v)`) makes a new value and edits nothing.
3. **Looking at a value runs the model** (`print`, `float`, `.item()`, `.cpu()`,
   `.tolist()`): once, for exactly what that value needs.

The code behaves as if every line ran at once. What is deferred is only the
work: nothing runs until a value is looked at, and then everything it needs
runs as one batched plan on an inference engine (SGLang, vLLM) or, where
gradients are needed, on a differentiable PyTorch backend.

**`with m:` sets the model of the lines under it**, as `with torch.no_grad():`
sets the grad mode. Inside, `witt.prompt`, `witt.prompts`, `witt.chat` and
`witt.token` are that model's, and `witt.current()` is the model itself:

```python
with m:
    p = witt.prompt("The Eiffel Tower is in the city of")
    p[-1][20].resid_post += 4 * v
    print(p.generate(16).text)
```

A prompt takes its model when it is made and keeps it after the clause ends,
so its shapes are known at once. Clauses nest (the innermost model wins), the
scope is per thread, and `m.prompt(...)` works anywhere, with or without a
clause. Outside any clause `witt.prompt` is a `RuntimeError`.

`python -m witt MODEL` opens an interactive session with all of this in a
terminal, on any platform (`docs/cli.md`).

`m.n_layers`, `m.d_model` and `m.vocab_size` give the model's sizes (the full
description is `m.spec`), and `m.token(" Paris")` the id of a one-token string:
mind the leading space, which a word inside a sentence has. `help(witt.load)`
lists every option (§9); on the CPU the torch engine runs in float32.

## 1. Addressing

Hidden states are addressed `prompt[tokens][layers].module`. Each `[]` binds
the next axis, left to right; a tuple binds several at once.

```python
p[3][5].resid_post          # token 3, layer 5           -> (d,)
p[3, 5]["resid_post"]       # the same
p[:, 10:12].attn_out        # every token, layers 10-11  -> (T, 2, d)
p[[2, 7]][-1].final_norm    # tokens 2 and 7, last layer -> (2, d)
p[-1].logits                # next-token logits          -> (vocab,)
loc = p[4][8]               # a reusable address prefix
loc.mlp_out, loc.resid_mid
p[3, 5, "resid_post"]       # a tuple can bind all three
p[2][3].attn_z[5]           # one attention head: attn_z is (heads, head_dim)
p[:, 3].attn_pattern[:, 5]  # head 5's attention: (T, keys)
```

**One type at every depth.** The hidden states of a run are one large tensor,
and everything above is a view into it: an `ActivationRef`. The prompt is the
root (depth 0); `p[3]` (depth 1) and `p[3][5]` (depth 2) are the same type,
one axis narrower each; `p[3][5].resid_post` (depth 3) is the same type again,
and from there it is used as a tensor (§2). `ref.depth` says how far a ref is
bound. A ref holds no numbers: only where to find them (prompt, tokens,
layers, module) and as of which edit (§3). Until the module is bound there is
no single shape (modules differ in width), so an address has no value: using
`p[3][5]` in arithmetic is a `TypeError` that says to bind a module.

A value's shape is `(token?, layer?, *features)`: the addressing order, with a
single index dropping its axis. A selector is an int, a slice, a list or an
integer tensor; a boolean mask is refused (select `mask.nonzero()`). Prefer
`p[:, 5]` to `p[:][5]` when you mean a tensor index: both address "every token,
layer 5", but on the tensor `x = p[:, 5].resid_post`, `x[:][5]` is row 5, as in
torch. On a hybrid or MoE model, `m.spec.layers_with("attn_z")` lists the layers
that have a site. An address that names no site fails at the bracket that is
wrong, with a `witt.SiteError`.

| module | what it is | where |
|---|---|---|
| `embed` | input to layer 0 | layer 0 |
| `resid_pre` | residual stream entering a layer | every layer |
| `attn_pattern` | attention probabilities, `(heads, keys)` per query token (computed on the torch backend; edited only by `block_`) | softmax-attention layers |
| `attn_z` | per-head attention output before `o_proj`, `(heads, head_dim)` | softmax-attention layers |
| `attn_out` | token-mixer output, exactly what joins the stream | every layer |
| `resid_mid` | stream after the attention add | every layer |
| `router_logits` | MoE router logits, before top-k | MoE layers |
| `mlp_act` | MLP activation, input of `down_proj` | dense-MLP layers |
| `mlp_out` | MLP / MoE output, exactly what joins the stream | every layer |
| `resid_post` | residual stream leaving a layer | every layer |
| `final_norm` | final norm output | last layer |
| `logits` | next-token logits (read-only) | last layer |

Asking for a site a model does not have is an error with the reason
(`mlp_act[3] does not exist: layer 3 is a MoE layer`).

`attn_pattern`'s keys are all the positions its run computes (a prompt's
tokens; for a generation, the prompt and the generated tokens but the last).
Keys after the query are zero, by causality. Fused attention kernels never form
these probabilities, so a state that reads them runs on the torch backend in
eager attention, whatever the engine; it is planned and batched like any other
state.

## 2. Activations are tensors

With its module bound, a ref is used like a `torch.Tensor`: it has a shape, a
dtype and a length at once, and takes every torch function, method and
operator; its numbers are computed when something looks at them. Whatever
torch computes from refs is a ref again (depth `None`: a value, not a place).

```python
h = p[:, 12].resid_post
h.shape, h.dtype, len(h)                             # (T, d), the model's dtype, T: nothing has run
d = (p[-1][20].resid_post - q[-1][20].resid_post).norm()
cos = torch.cosine_similarity(h, v, dim=-1)          # (T,)
probe(h.float())                                     # an nn.Module; einops works too
float(d), cos.tolist(), h.cpu()                      # each of these runs what it needs
if d > 3: ...                                        # so does a branch
```

* **A ref is witt's own type, not a `torch.Tensor`.** torch treats it as a
  tensor (through `__torch_function__`), so torch code needs no change. Code
  that asks for the type itself takes the computed value, `h.cpu()`, a plain
  tensor: `isinstance(x, torch.Tensor)` checks, an optimizer's parameters,
  `nn.Parameter(h.cpu())`. `torch.tensor(h)` and `np.asarray(h)` compute it
  too; several scalars stack with `torch.stack([a, b])` (`torch.tensor([a, b])`
  takes numbers only).

* **Shape errors are raised where you write them**, by the same torch kernels,
  on shapes alone: `h + torch.zeros(5)` fails at that line.
* **A computed value is a plain tensor.** `x.cpu()`, `x.to(device)` and
  `x.numpy()` give it; so do `float`, `.item()`, `.tolist()`, `print`, an `if`,
  an index (`names[x.argmax()]`). Values are delivered on the CPU.
* **Looking again costs no forward.** A value computed from activations
  (`d`, `cos`) keeps its result. An activation itself (`h`) keeps no numbers:
  it is an address, and each look reads the store, where the hidden states
  that were computed are kept (below). `h.cpu()` is a copy that is yours.
* **A result whose shape depends on the numbers is computed at once**:
  `h[h > 0]`, `x.nonzero()`, `torch.allclose(a, b)`.
* **A value is as it was at the line that read it.** Edit the prompt later and
  `h` still holds the earlier state (§3): comparing before and after an edit
  is two tensors.
* **A computed value is the tensor it holds.** Once a value (not an
  activation) has been looked at, in-place operations change it, as they
  change any tensor, also through a view of it (`d[0].zero_()`), and later
  operations use it as it is then.
  `v = h.detach().clone().requires_grad_()` gives a trainable plain tensor
  that starts at an activation's value; an optimizer steps it.
* **Two things work differently.** `torch.autocast` does not apply to lazy
  operations (witt computes them later, outside the block; it warns): look at
  the value inside the block to compute it there. A plain tensor you used in a
  lazy operation must not be modified in place before that operation is
  computed: witt would read the changed numbers, so it reports it instead
  (`x.clone()` where you use it, if you keep changing `x`).

### One plan for many values

Each value you look at is one plan: one batched engine call for the states it
needs. As in PyTorch, a Python loop over single reads works and a vectorized
read is faster:

```python
for l in range(m.n_layers):
    print(float(p[-1][l].resid_post.norm()))         # works: one forward a layer
p[-1, :].resid_post.norm(dim=-1).tolist()            # one forward for all of them
torch.stack([metric(v) for v in variants]).tolist()  # one plan for a list of values
a, b = witt.compute(d, cos)                          # ... or several values, as plain tensors
```

### What is kept

A prompt's hidden states are one table, token × layer × module. Nothing of it
exists until you refer to it, and what is computed is kept in one place, the
store. The rules:

* **A read keeps exactly what it refers to.** `p[:3][1].resid_post` keeps three
  vectors. There is no read-ahead: a loop over layers runs the prompt once a
  layer, so read them together when you want them all.
* **A run stops at the last token and the deepest layer it is read at.** A
  hidden state depends on the tokens up to its own and the layers up to its
  own, so `p[:3][1].resid_post` runs three tokens through the first layers,
  however long the prompt and however deep the model. (All tokens run for an
  attention pattern, for gradients, and while a generation is monitored; a
  serving engine runs every layer for a batch in which something generates,
  and under tensor parallelism.)
* **A read computes only what is blank.** After the read above,
  `p[2:4][1].resid_post` finds token 2 kept and asks the model for token 3
  alone. If nothing it refers to is blank, the model does not run.
* **Part of a vector comes with the whole of it** when the read is small: one
  number, one attention head (`attn_z[5]`), a norm, three logits. The next
  part or reduction of that vector is then worked out from what is kept,
  without the model. When a read would bring more than 1 MB that way (whole
  rows of logits, a sweep over many tokens and layers), only the part travels
  and is kept.
* **A generation shares its prompt's vectors.** At the prompt's tokens a
  generation and the prompt are the same units, computed and kept once. What
  the generation produced is kept under the generation alone.
* **An edit blanks only what it can change.** An edit at token T, layer L
  reaches the tokens ≥ T at the layers ≥ L and nothing else, so after it the
  earlier tokens and the lower layers are still kept (§3).
* **What is kept belongs to its prompt.** A clone starts with what its
  parent has kept of the state it was made from: it gets a copy of the index,
  pointing at the same vectors, and from then on each adds to its own. It does
  not hold its parent, so a search that goes on from an edited clone each step
  keeps the newest one alone. The same text made into a prompt
  again is another prompt, with nothing kept: clone a prompt to branch from it.
* **It is bounded.** `witt.load(..., cache_bytes=...)` is the store's limit
  (4 GB by default); over it, the least recently used entries go first and are
  computed again if asked for. What was kept for a prompt goes with the last
  prompt that could refer to it.

A loop over *variants* (a new prompt each time) runs each variant: build them
all, then compute.

`witt.compute(*values)` computes everything passed to it in one plan: prompts
that don't depend on each other run in one batched engine call, and activations
several values need are captured once. One value gives one tensor and several a
list; a tuple, list or dict of values comes back as the same structure, a
generation as its token ids, and anything that is not lazy as it is.

## 3. Edits

An in-place operation on an activation records an edit of its prompt. It
changes what the model computes from then on: every later read of the prompt,
and every generation from it.

```python
x = p[:, 10].resid_post
x += 4 * v                          # steer: add at every token
x[3] = q[3][10].resid_post          # a row, from another prompt's run
x[1, :8] = 0.0                      # an index narrows the place: token 1, features 0-7
p[2][8].mlp_out *= 0.0              # scale
p[2][8].attn_out.zero_()            # zero-ablation; for mean-ablation, assign the mean
p[3][9].attn_z[5] = 0.0             # one attention head
x.clamp_(min=-10, max=10)           # any in-place torch method; F.relu(x, inplace=True) too
x[..., 5] = 0.0                     # one feature; also a list of them, a mask: x[..., [5, 9]] *= 2
x.T[0] = 0.0                        # through a view: x.T, x.view(...), x.unbind()[i], x.detach()
p[1][1].mlp_out = p[1][1].mlp_out + v    # an assignment: the right side is the state before this line
```

The rule is torch's: whatever would change `x`'s memory if `x` were a plain
tensor edits the activation, and nothing else does.

* **A line changes the entries it names.** `x[..., 5] = 0` holds feature 5 at 0,
  and every other feature is what the model makes of it, whatever is edited
  later; `x[::2] *= 2` acts on every other token, `x[x > 3] = 3` on the entries
  above 3 at that line.
* **An assignment sets numbers; `+=` and `*=` act while the model runs.**
  `x[...] = 2 * x` reads `x` as it is at that line, and sets twice that.
  `x *= 2` doubles whatever arrives there. For one layer, edited last, that is
  the same. Two cases tell them apart. Several layers: with
  `x = p[:][10:16].resid_post`, `x += v` adds `v` at each of the six layers, on
  top of what the layers below pass on, while `x[...] = x + v` gives each layer
  what it had, plus `v` once. A later edit further down: `x *= 2` doubles what
  comes of it, while `x[...] = 2 * x` stays the numbers it was given.
* **Pure operations never edit.** `x + v`, `x.add(v)`, `x.clamp(max=3)` are new
  values. So is `x.clone()`, and in-place operations on such a value change
  that value only.
* **Views write through.** Basic indexing (`x[3]`, `x[2:5]`, `x[..., :8]`,
  `x[None]`) and torch's view functions (`x.T`, `x.view(...)`, `x.narrow(...)`,
  `x.select(...)`, `x.unbind()`, `x.split(...)`, `x.detach()`, `x.data`, ...)
  share the activation's memory, so an in-place change through them edits the
  prompt, and `x` shows it.
* **A selection of tokens or layers is still the place**, also where torch
  would copy: selectors are kept as written, never turned into memory, so
  `x[[1, 4]]` (distinct tokens, or layers) is a narrower ref of depth 3 and
  `x[[1, 4]].zero_()` edits those tokens. Any other advanced index (a mask,
  a list of features, a token twice) gives a value: `x[x > 0].zero_()`
  changes that value only, while `x[x > 0] = 0`, `x[..., [1, 5]] = 0` and
  `x[..., [1, 5]] += v` edit.
* **Everything in place counts:** methods ending in `_`, `inplace=True`
  (`F.relu(x, inplace=True)`, `nn.ReLU(inplace=True)(x)`), functional forms
  (`F.leaky_relu_(x)`), initializers (`nn.init.normal_(x)`), `out=x`.
* **Numbers you take out are yours.** `x.cpu()`, `x.numpy()`, `np.asarray(x)`
  hand out the model's numbers; changing them does not edit the model (edit
  `x` itself).
* **Edits apply in the order written**; a later one wins where they overlap.
  The prompt's `version` counts them. Each is recorded once, for its whole
  region, and kept as written: `p.edits` lists them, and
  `p[2][10].resid_post.edits` those that wrote that activation (its trace).
* **A tensor read earlier keeps its value.** Hold `before = p[-1][20].resid_post`,
  edit `p`, and `before` still reads the state before the edit; `p[...] = before`
  puts it back. An address prefix (`loc = p[4][8]`) is such a snapshot too. An
  in-place change through `before` applies to the prompt as it is now, though,
  as through shared memory.
* What torch refuses in place is refused at the line that writes it: a value
  that does not broadcast (`witt.EditError`, also a `RuntimeError`), a dtype
  the activation cannot hold, a list or an array assigned into a row. One thing
  more is refused: `NaN` assigned to features picked by a list or a mask (it
  marks the ones an edit leaves alone).
* A token past the end of a prompt is one a generation will produce: it can be
  edited (`p[len(p) + 3][20].resid_post += v` steers that one position), not
  read through the prompt.

Edits accumulate, so a sweep makes one branch per variant: `p.clone()` is a new
prompt with `p`'s tokens and its edits so far.

```python
diffs = []
for layer in range(m.n_layers):
    v = corrupt.clone()                               # corrupt as it is (say, noised), branched
    v[-1, layer].resid_post = clean[-1, layer].resid_post
    diffs.append(metric(v))
effects = torch.stack(diffs).cpu()                    # one plan for every variant
```

Edits on the residual stream (`resid_*`, `embed`) replace or move the whole
stream; edits on a component (`attn_out`, `mlp_out`, ...) change only what that
block contributes. A set reads back exactly.

**What an edit costs.** It reaches the rectangle of tokens at and after its
first token, at its layer and above; a later read inside that rectangle runs
the prompt, one outside it is still kept. However many edits a prompt has, a
run applies a collapsed form of them: an edit hidden behind a later assignment
of the same tokens is skipped, and assignments, `+=` and `*=` on the same
tokens become one step, so a thousand `+=` in a loop cost one. The records
themselves are untouched, and a tensor read between two edits still shows the
state between them. An activation that an assignment decides is known without
the model: reading back what you assigned runs nothing.

**How an edit runs.** `+=`, `-=`, `*=` and `/=` (by a number or a tensor),
`zero_()`, `fill_()` and assignment are applied inside the engine, at no extra
cost: on a whole activation or on any part of it, at tokens a generation will
produce too. A line that is made from the numbers there reads them first, one
more forward of the prompt as it was: a function of them (`x.clamp_(...)`), a
mask of them (`x[x > 0] = 0`), an assignment that has the place itself on the
right (`x[...] = x / x.norm()`, `x[...] = 0.5 * x + v`). Where `x *= 0.5` and
`x += v` say what you mean, they save that forward, and they work at tokens to
come, where there is nothing to read.

### Edits witt adds

Edits whose change is computed from the activation, inside the engine. Like
PyTorch's in-place methods, they end in an underscore.

```python
x.project_out_(directions)                 # remove a subspace (a refusal direction)
x.clamp_along_(axis, min=tau)              # bound the projection on a direction (activation capping)
x.add_normed_(v)                           # x + ‖x‖·v̂: injection at the state's own scale
x.add_lowrank_(A, b, B)                    # x + (x·A + b)·B: a learned low-rank intervention (§5)
x.set_features_(sae, [101], 8.0)           # clamp SAE features (§7)
x.scale_features_(sae, [2048], 0.0)        # ablate SAE features
p[:, 9].router_logits.route_(on=[3], off=[5])     # experts on/off before the router's top-k
p[5:, 9].attn_pattern[:, 3].block_([0, 1])        # knockout: queries 5.. cannot attend to keys 0, 1 in head 3
```

`block_` removes query → key edges; each blocked query's attention renormalizes
over the keys left (a block that leaves a query no key is an error).

## 4. Generation

```python
gen = p.generate(32, temperature=0.7, top_p=0.9, seed=0)   # from p as it is now
gen.text, gen.tokens, gen.token_ids     # looking runs it; sampled once, then fixed
gen[:][20].resid_post                   # activations at generated positions (31, d)
p[witt.GEN][20].resid_post += v         # an edit of every position a generation will produce
p[witt.ALL][20].resid_post += v         # ... and of every prompt position too
a, b = witt.compute(gen, other_gen)     # sample several generations in one plan
```

`witt.GEN` is the positions a generation feeds back, after the prompt. They do
not exist yet, so `p[witt.GEN]...` can be edited, not read; read generated
positions through the generation. The first generated token is predicted at
the prompt's last position, so to steer every sampled token, edit `witt.ALL`.
The same `seed` gives the same sample from the same distribution (on SGLang,
in its deterministic mode: `engine_args={"enable_deterministic_inference": True,
"sampling_backend": "pytorch"}`), so a steered and an unsteered run can share
their sampling noise.

A generation has exactly `max_new_tokens` tokens (default 32); `gen.text` stops
at the first end-of-sequence token. Its token axis is the generated positions
whose activations exist (all but the last token, which is never fed back), and
`gen[:][-1].logits` row i predicts `gen.token_ids[i + 1]`.
Reading prompt positions next to a generation of the same version costs no
extra forward. Sampling is greedy at temperature 0; otherwise from the tempered
distribution, restricted by `top_k` (0: all tokens) and `top_p` (the smallest
set reaching that probability). `gen.logprob()` scores the sampled tokens
under the model's own distribution (temperature 1, untruncated), and
`p.logprob()` the prompt's own tokens, each given the ones before it.

### Where it ends

With `stop=True` the generation itself ends at an end-of-sequence token
(`m.eos_ids`); with `stop="</think>"`, a token id or a list of them, at these
too. That token is then its last one:

```python
gen = p.generate(500, stop=True)        # at most 500 tokens
gen = p.generate(500, stop="</think>")  # its reasoning alone
len(gen.token_ids)                      # how many it came to
```

How many tokens there are is known once it has run, so asking for `len(gen)`, or
naming one of its positions, runs it. The members of a group
(`g.generate(500, stop=True)`) run together, and each ends where it ends.

### A token at a time

`p.step()` is the prompt and the token the model says next: a new prompt, which
has the edits of `p` and what is computed of its tokens. `p` stays as it is.

```python
q = p.step()                            # one token more; p.step(5): five
q[-1][20].resid_post += v               # an edit of the new token, before the next one
q = q.step()
```

Steps end in the tokens that `p.generate(n)` has. An edit of `witt.GEN` is one of
each token as it comes. A step runs over the whole prompt, so for many tokens at
once use `generate`.

### Continuous thoughts

`latent=k` makes the first k generated inputs the model's own state one
position back instead of a sampled token's embedding (Coconut-style latent
reasoning): position P takes the final norm's output at the last prompt token,
P+1 the output at P, and so on. Language decoding resumes after them.

```python
gen = p.generate(32, latent=6)                       # 6 thoughts, then language
gen[:6][0].embed                                     # the fed states (6, d)
gen[:][20].resid_post                                # read and steer as usual
p.generate(32, latent=6, latent_from=(20, "resid_post"))   # another source site
```

The k tokens sampled during the thoughts are placeholders. The engine keeps
the fed states on the device between decode steps and records them, so new
reads and `gen.logprob()` replay the run with exactly those inputs.
`gen.logprob()[..., k:]` scores the language after the thoughts; gradients flow
through every position but not around the loop (the fed states are constants
in the replay). `gen.logprob(through_thoughts=True)` recomputes the thoughts in
sequence on the torch backend and backpropagates along the chain as well
(Coconut-style training), at one forward per thought. It needs softmax
attention in every layer: hybrid models with linear-attention layers
(Qwen3-Next) keep a running state that transformers overwrites in place from
step to step, which autograd cannot follow, so they raise an error there.

### Monitoring while it runs

`witt.monitor` reports a generation's hidden states position by position while
the engine is still generating:

```python
g = p.generate(256)
score = g[:][20].resid_post @ u                  # a probe; any activation of g, or a row-wise value
mon = witt.monitor(g, when=" cannot", score=score, top=g[:][-1].logits.topk(5))
for ev in mon:                                   # as each position is computed
    print(ev.step, ev.piece, ev["score"], ev.previous and ev.previous["top"])
mon.values["score"]                              # afterwards: the whole (255,) value, kept
```

An event is one generated position: `ev.token` is the token fed in there (the
one generated at the step before), `ev.values` each value at that position
(evaluated one row at a time), and `ev.previous` the event one position back,
whose state predicted this token. `when` picks the events reported: `None`
(every position), token ids, strings (reported where the generated text
completes one), or any `callable(ev)`, such as `lambda ev: float(ev["score"]) > 3`.
Iterating runs the generation in a background thread; `mon.run(callback)` runs
it in the calling thread and calls back from the thread that receives the
rows (a callback must not compute: the model is busy). A group is monitored
as a whole, `witt.monitor(gg, s=gg[:][:][20].resid_post @ u)`, and
`ev.member` says whose position an event is.

A value may also be a function of the generation. That is how to watch one that
may stop early, whose positions cannot be named before it has run; and in a group
it is called with each member's generation, so it can be any expression:

```python
g = p.generate(500, stop=True)
mon = witt.monitor(g, score=lambda g: g[:][20].resid_post @ u)      # g[:], g[5:]: to its end
mon = witt.monitor(gg, size=lambda g: g[:][20].resid_post.norm(dim=-1))
mon.values["size"]                               # for a group, a list: one value per member
witt.monitor(g).run(lambda ev: print(ev.piece, end=""))             # no value: the tokens alone
```

On a serving engine a monitored read leaves the GPU in the forward's one copy
of captures, and a thread in the engine process writes it to shared memory
when that copy completes; the client picks it up within a millisecond. The
engine never waits for either ([what it costs](performance.md#4-watching-a-generation)).
Leaving the loop early does not stop the
generation. A generation sampled before is replayed as a prefill of its own
tokens, so its events then arrive together.

## 5. Gradients

Gradients are PyTorch's. A value that depends on a tensor that requires grad
carries a gradient, and such work runs on the torch backend automatically.

```python
v = torch.zeros(d, requires_grad=True)
p[:, 10].resid_post += v                         # v is a parameter of the run
opt = torch.optim.Adam([v], lr=1e-2)
for step in range(100):
    loss = -p[-1].logits.log_softmax(-1)[target]     # recomputed with v as it is now
    opt.zero_grad(); loss.backward(); opt.step()
    print(loss.item())
```

**An edit value that requires grad is a parameter**: every computation reads
it as it is then, so a training loop is an ordinary PyTorch loop over one
prompt, and nothing that depends on it is ever served from a cache. (A plain
tensor is a value: it is used as it was when you wrote the edit, and modifying
it in place before the edit has run is reported, not silently read. Pass
`x.clone()` if you keep changing `x`.)

Gradients with respect to activations (attribution) are one forward and one
backward, by either of PyTorch's two spellings:

```python
paris, rome = m.token(" Paris"), m.token(" Rome")
metric = p[-1].logits[paris] - p[-1].logits[rome]
(g,) = torch.autograd.grad(metric, p[:, :].resid_post)        # (T, L, d)
ga, gb = torch.autograd.grad(metric, [p[-1, 5].resid_post, p[-1, 9].mlp_out])   # one backward for both

h = p[:, 12].resid_post
h.retain_grad()                      # as for any tensor that is not a leaf
metric.backward()
h.grad                               # (T, d)
```

The output is a scalar: for one metric per group member, take their sum
(members are independent, so each member's gradient is its own metric's). An
activation keeps the version it was read at, so one read before an edit names
a state the metric no longer depends on: `torch.autograd.grad` says so.
`logits` (read-only) and `attn_pattern` (formed inside the attention kernel)
have no gradient; take it at `final_norm`, or per head at `attn_z`. Under
`torch.no_grad()` nothing is kept on a graph, and everything can run on the
engine.

**Rollout and replay (latent RL).** A generation runs on the engine with edit
values detached (rollout); `gen.logprob()` replays the sampled tokens
teacher-forced under the same edits, differentiably:

```python
w = torch.zeros(d, requires_grad=True)
g = m.prompts(batch_of_prompts)
g[:][witt.GEN][12].resid_post += w
gens = g.generate(32, temperature=1.0)            # engine speed
reward = score(gens.texts)
logp = gens.logprob()                             # (B, 32): the replay, on the autograd graph
(-(reward - reward.mean())[:, None] * logp).mean().backward()
```

**Interventions that depend on the activation.** A steering vector adds the
same thing everywhere; `add_lowrank_` adds an affine function of the activation
through a rank-r bottleneck, `x + (x·A + b)·B` (ReFT-style; LoReFT is
`A = (W − R)ᵀ`, `B = R`). Its parameters train like a vector's, through rollout
and replay:

```python
A = torch.zeros(d, 4, requires_grad=True); b = torch.zeros(4, requires_grad=True)
B = (0.01 * torch.randn(4, d)).requires_grad_()
g[:][witt.GEN][12].resid_post.add_lowrank_(A, b, B)
```

**Memory.** Until `backward()`, a differentiable forward keeps every layer's
activations. With `grad_checkpoint` (on `witt.load`; default `"auto"`: when a
batch would take more than half of the free GPU memory) each decoder layer
keeps only its input and is recomputed during backward, for about a third more
compute. Edits, probes and reads behave exactly as without it.

## 6. Groups and chats

```python
g = m.prompts(["The capital of France is", "The capital of Italy is"])
g[:][-1][10].resid_post                 # (2, d): stacked over prompts
g[:][witt.ALL][10].resid_post += v      # one edit per member
g[:][-1][10].resid_post = rows          # (2, d): row i to member i
g[0], g[1:]                             # one member (a prompt); the address of some
g[:][-1].logits.topk(5)                 # (2, 5) each: reduced per member, where it lives

c = m.chat([{"role": "user", "content": "Is Canberra the capital?"}])
c[c.user[0]][10].resid_post             # every token of the user message
c[c.user[0][-1]][10].resid_post         # its last token
```

A group read that would be ragged across members is an error, never padding;
a ragged selection can still be edited (`g[:][:][10].resid_post *= 0.5`).

### A conversation

A chat with one message more is a new chat; the one before stays as it is.

```python
c = m.chat([{"role": "user", "content": "Is Canberra the capital?"}])
c[c.user[0]][10].resid_post *= 0.5
g = c.generate(500, stop=True)          # the answer, up to its end
c = c.add_assistant(g)                  # or a text: c.add_assistant("Yes.", reasoning_content="...")
a = c.assistant[-1]                     # the tokens of the answer, without its reasoning
c[a.reasoning][20].resid_post           # those of its reasoning (a.reasoning is None: there is none)
c = c.add_user("And of Peru?")          # also add_system(text), add(message)
```

It has the tokens that `m.chat` gives for the longer list of messages. So where
the template leaves out the reasoning of earlier answers (Qwen3's does, once a
user message follows), it is gone from the new chat, and `a.reasoning` of that
answer is None there; `c` before that still has it.

**Edits stay on their tokens.** The new chat has the edits of the one before,
each on the tokens it was made on, wherever they are now; an edit of tokens that
are left out goes with them. `witt.ALL` is every token, so the new ones too.
`witt.GEN` is what the model generates: the answer that was generated under it,
and what the new chat generates, not a message you wrote.

**What was computed is kept**: the states of the tokens both chats begin with,
and those read of a generation that became the answer, are not computed again.

## 7. Moving less data

Reading an activation moves every number it names off the device. When torch
code asks an activation for less, the reduction runs on the device and only
its result moves. There is nothing to call: these forms are recognized.

```python
p[:, 12].resid_post @ B.T               # (T, k) coordinates along k directions; also F.linear(x, B)
p[-1].logits[[paris, rome]]             # two numbers: only their rows of the LM head run
p[:-1].logits.log_softmax(-1)[..., ids] # chosen tokens' log-probabilities (softmax: probabilities)
vals, ids = p[-1].logits.topk(10)       # the 10 largest logits and their tokens
p[-1].logits.argmax(-1)                 # ... also max(dim=-1)
sae.encode(p[:, 12].resid_post)[..., [101, 2048]]   # two SAE features
```

Each gives exactly what torch gives on the whole activation, in float32
arithmetic. A cast, `detach()` or `clone()` in between does not matter
(`x.float() @ B.T`); a form that is not recognized is computed from the whole
activation, which is correct and moves more. `m.last.plan.describe()` shows
each capture and its reduction (`resid_post.12~project`): the way to check.
A trainable probe (`x @ w` with `w.requires_grad`) is computed on the graph
instead, so that `w` gets its gradient.

### Logit lens

`x.lens()` reads a residual stream (`embed`, `resid_mid`, `resid_post`) as the
logits it would give at the last layer: final norm and unembedding, on the
device. Reduce it there: a vocabulary row per token and layer is large.

```python
lens = p[:, :].resid_post.lens()                  # (T, L, vocab), lazy
vals, ids = lens.topk(5)                          # (T, L, 5) each
lp = lens.log_softmax(-1)[..., [paris]]           # (T, L, 1): when does the answer appear?
lens[..., [paris, rome]]                          # (T, L, 2): two tokens' logits, two head rows
tuned = p[:, 12].resid_post.lens((A, b))          # tuned lens: x + x·A + b first
```

A tuned-lens translator `nn.Linear` gives `A = weight.T`, `b = bias`.
`logits.next_logprob()` (of logits or a lens) is the log-probability of the
token that actually follows each position; through a lens it needs that token,
which the serving engines do not track: it runs on the torch engine.

### SAE features

A sparse autoencoder (SAELens or Gemma Scope weights, `.npz` or `.safetensors`)
reads and edits features on the device. Only the chosen features' encoder and
decoder rows travel with the program, whatever the SAE's width.

```python
sae = witt.SAE.load("layer_12/width_16k/params.npz")
sae.encode(p[:, 12].resid_post)[..., [101, 2048]]       # (T, 2) activations
p[:, 12].resid_post.set_features_(sae, [101], 8.0)      # clamp a feature
p[:, 12].resid_post.scale_features_(sae, [2048], 0.0)   # ablate a feature
```

An edit changes only the chosen features' share of the reconstruction and keeps
the rest of the activation, reconstruction error included:
`x' = x + (f' − f)·W_dec[features]`, with `f' = target` (set) or `f·factor`
(scale). Feature activations are JumpReLU (ReLU without a threshold); a TopK SAE
read through a subset of its features is treated as ReLU.
Whether the encoder sees `x` or `x − b_dec` follows the SAE: `SAE.load` reads
it from a `cfg.json` beside the file (SAELens' `apply_b_dec_to_input`), takes a
Gemma Scope `params.npz` as not centered, and accepts `centered=True/False`.

## 8. Methods library

```python
from witt.methods.patching import activation_patching, attribution_patching, path_patching
from witt.methods.steering import fit_steering, reinforce_steering
from witt.methods.collect import collect

res = activation_patching(m, clean, corrupt, metric)       # one batched plan
res.patched, res.effects, res.normalized                   # (T, L): metric patched, minus corrupt, recovered
activation_patching(m, "The Louvre is in", "The Colosseum is in", metric, tokens=[-1])
                                                           # unequal lengths: positions from each end
est = attribution_patching(m, clean, corrupt, metric)      # the same fields, one forward+backward
pp = path_patching(m, clean, corrupt, metric,              # (senders,), three batched stages
                   senders=[(9, "attn_z", h) for h in range(16)],
                   receivers=[(10, "attn_z", 7)])
v = fit_steering(m, prompts, targets, layer=12)            # supervised
v = reinforce_steering(m, prompts, reward_fn, layer=12)    # rollout + replay
collect(m, texts, {"h12": lambda p: p[:, 12].resid_post @ B.T}, "acts/")
```

Recipes from recent papers (`docs/research-recipes.md` maps each paper to its
recipe and an example that reproduces it):

```python
from witt.methods.directions import mean_difference, ablate_direction, select_direction, refusal_score
from witt.methods.verbalize import patchscope, inject, placeholders
from witt.methods.probes import token_rows, fit_probe, auroc
from witt.methods.diffing import activation_difference, lens
from witt.methods.reasoning import trace, resample, suppression, receiver_heads

d = mean_difference(m, harmful, harmless)                 # (L, d): refusal direction, CAA, persona vectors
ablate_direction(p, d.unit(14))                           # out of every residual state, every position
gen = patchscope(s[-1][8].resid_post, m.prompt(IDENTITY), layer=8)   # the model reads a state
inject(c, placeholders(c, tok), vectors, norm=300.0)      # an explainer reads injected vectors
probe = fit_probe(*token_rows(m, texts, labels, layer=22))  # deception-style linear probes
diff = activation_difference(base, tuned, texts, layer=12)  # what a finetune changed
rs = resample(m, trace(m, question, cot), answer_of)       # which reasoning sentences matter
```

Path patching measures a sender's effect through the receivers only: the
sender takes its corrupt value, every `attn_out` / `mlp_out` between it and the
receivers is frozen at its clean value, and the receivers' resulting values are
moved into a clean run. Sites are `(layer, module)` or `(layer, "attn_z", head)`
on `attn_z`, `attn_out`, `mlp_act` and `mlp_out`.

## 9. Engines

| | `engine="sglang"` / `engine="vllm"` | `engine="torch"` |
|---|---|---|
| what | a serving engine with witt's hooks | transformers model, out-of-place hooks |
| best for | sweeps, generation, collection at scale | small runs, CPU, gradients |
| gradients | via an on-demand torch backend | itself |

The two serving engines run the same programs with the same results; code
written against one runs on the other unchanged. (One sampling difference:
with both `top_k` and `top_p` set, SGLang takes the nucleus before the top-k
cut, `docs/sglang-integration.md` §6.)
`witt.load(path, engine="sglang", engine_args={...})` passes engine options to
the engine in its own names (tensor parallelism: `{"tp_size": 2}` on SGLang,
`{"tensor_parallel_size": 2}` on vLLM). In a script, put the code under
`if __name__ == "__main__":`: a serving engine starts processes that import the
script again. Other options:

| option | effect |
|---|---|
| `device="cpu"` / `"cuda"` / `"mps"` / `"auto"` | the torch backend's device (default: a CUDA device if one can be used, else an Apple GPU, `"mps"`, else the CPU; `"auto"` spreads over every CUDA GPU) |
| `trust_remote_code=True` | run the Python code a checkpoint brings along for its model, config or tokenizer: only for one you trust. It works if the model is built like the ones witt knows |
| `dtype="float32"`, or `torch.float32` | weights and activations (default: float32 on the CPU, bfloat16 on a GPU, float16 on an Apple GPU before macOS 14). SGLang runs in bfloat16 or float16 only, and refuses others. In bfloat16 a value depends slightly on what is batched with it (padding, attention kernels): compute a baseline in the same plan as the variants it is compared with. In a mixture-of-experts model, in any dtype, such a difference may choose another expert where two are rated equally, and what follows then differs by more |
| `release_during_grad=("kv_cache",)` | on one GPU, the engine gives its memory back while gradients are computed (SGLang: the KV cache; vLLM's sleep mode: KV cache and weights) |
| `grad_device="auto"` | the gradient backend spreads a large model over every visible GPU |
| `grad_checkpoint=True / False / "auto"` | recompute decoder layers during backward (default: when a batch would fill the GPU) |

Supported architectures and limitations: `docs/sglang-integration.md`,
`docs/vllm-integration.md`.

## 10. Everything witt adds to PyTorch

The rest is `torch`. These are all the names to know. (What was done to a
prompt can be read back, too: `p.edits` is every edit made to it, as written,
and `p[tokens][layers].module.edits` those that wrote that activation.)

| | |
|---|---|
| the type | `witt.ActivationRef`: every depth of `prompt → tokens → layers → module` (`ref.depth`), and every value computed from them |
| load | `witt.load(path, engine=...)` → model; `m.n_layers`, `m.d_model`, `m.vocab_size`, `m.token(text)`, `m.tokenizer`, `m.spec` |
| roots | `m.prompt(text or ids)`, `m.prompts([...])`, `m.chat(messages)`; `p.clone()`, `p.step(n)`, `p.generate(n, stop=..., ...)`, `p.logprob()`, `p.token_ids`, `p.tokens`, `p.text`, `p.find(words)`, `p.version` |
| chats | `c.user[i]`, `c.assistant[i]`, `c.system[i]`, `c.messages[i]`: spans of tokens, `span[a:b]`, `span.reasoning`; `c.add_user(text)`, `c.add_assistant(text or generation)`, `c.add_system(text)`, `c.add(message)` |
| addresses | `p[tokens][layers].module`, where the tokens can be words of the text: `p["Eiffel Tower"]`; `witt.GEN`, `witt.ALL`; `witt.MODULES` |
| generations | `g.text`, `g.tokens`, `g.token_ids`, `g[tokens][layers].module`, `g.logprob()` |
| edits | PyTorch's in-place operations, and `project_out_`, `clamp_along_`, `add_normed_`, `add_lowrank_`, `set_features_`, `scale_features_`, `route_`, `block_` |
| reductions | PyTorch's (§7), and `x.lens()`, `x.words(k)`, `logits.next_logprob()`, `witt.SAE` |
| computing | looking at a value; `witt.compute(*values)` for one plan; `witt.monitor(g, when=..., **values)` |
| gradients | `torch.autograd.grad`, `.backward()`, `.retain_grad()` / `.grad`, `torch.no_grad()` |
| errors | `witt.WittError`: `SiteError`, `CompileError`, `WireError`, `BackendError` |
