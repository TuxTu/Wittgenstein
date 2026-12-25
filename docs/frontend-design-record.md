# Frontend design record

Status: **implemented** in `witt/frontend/` (the discussion was suspended on
2026-10-21 and resumed when the front end was built; it was rebuilt on
2026-11-16 around "an activation is a `torch.Tensor`", and on 2026-11-22
around one type of witt's own for the whole hierarchy, as §1-§3 settle it).
This records the decisions and their reasons; `docs/guide.md` is how to use
the result.

Legend: **[settled]** confirmed by the designer · **[proposed]** suggested but
not confirmed · **[open]** explicitly deferred · **[built]** chosen by the
builder for an open item and implemented, not yet confirmed by the designer
(§6a lists every one of these: they are the places to push back on).

---

## 1. Philosophy

- The internal states of a model are treated as one large tensor, addressed
  hierarchically: `prompt group → prompt → token → layer → module`. **[settled]**
- Hidden states are **not** tensors themselves. They are handles that are
  *treated* as tensors in operations; a materialized result is a plain
  `torch.Tensor`, never a subclass. **[settled]** Why: results flow into
  ordinary PyTorch code (losses, optimizers, plotting, other libraries), and a
  subclass would carry lazy behaviour and `__torch_function__` overhead into
  every one of those operations. Only the handles are lazy.
- Operations are lazy: they record a computation graph that is evaluated later.
  **[settled]**
- KV-cache reuse is not a goal (memory is the binding constraint on most
  devices). Each run is a full forward over the prompt; the only reuse is of
  activations already captured, weighed against the cost of re-executing.
  **[settled]**

## 2. Addressing

| level   | kind                       | selector allowed                     |
|---------|----------------------------|--------------------------------------|
| prompt  | root of the hierarchy      | —                                    |
| token   | tensor axis                | int, slice, list, integer tensor     |
| layer   | tensor axis                | int, slice, list, integer tensor     |
| module  | scalar discriminator       | **exactly one** module name          |

- **Strict left-to-right binding.** Each `[]` binds the next unbound axis.
  `p[3, 5]` consumes the tuple in order and equals `p[3][5]`. **[settled]**
- **Homogeneous until the module.** Token and layer are true tensor axes.
  Module is not an axis in the tensor sense: different modules have different
  trailing shapes (`resid_post` → `(d_model,)`, `attn_z` → `(n_heads, d_head)`,
  MLP internals → `(d_ff,)`). Multi-module selectors are therefore disallowed.
  **[settled]**
- A module name is a label for a position in the within-layer execution order.
  **[settled]**
- **Partial references are valid objects.** `p[3][5]` (module unbound) is an
  address that can be held, passed around, and narrowed; it becomes
  tensor-like once the module is bound. A partial reference is a reusable
  prefix: `loc = p[3][5]; loc["resid_post"]; loc["mlp_out"]`. **[settled]**
- Padding modules to a common width was rejected: it turns a loud type error
  into silently wrong reductions. **[settled]**

## 3. The ActivationRef

In code (`witt/frontend/ref.py`, `address.py`, `roots.py`): `ActivationRef` is
the one type. What a ref points at is a flat `Location` (root, version,
selectors, module). Depth 0 is the root, which also owns the tokens and the
patch list (`Prompt`, `Generation`: subclasses, as `nn.Parameter` is a
`torch.Tensor`); depths 1–3 are plain `ActivationRef`s; a prompt group is a ref
one level above the roots (depth −1).

- An `ActivationRef` is a **view**: a pointer to its prompt plus selectors
  `[token, layer, module]`, a `depth` (how many axes are bound), and a
  `version`. It holds no values. **[settled]**
- **Flat, not chained.** A view never points at its parent view; the path is
  fully recoverable from the selectors. Same as a torch view, which stores an
  absolute storage offset rather than a parent pointer. **[settled]**
- **The prompt is the root ActivationRef** (depth 0). There is no separate
  "activation space" object and no dictionary of refs. **[settled]**
- The whole activation space of a prompt is **not instantiated** until an exact
  reference is read or written. Overlapping selections are views onto the same
  thing, not separate objects. **[settled]**
- Difference from torch: torch compiles an index into strides immediately and
  discards it; ours keeps selectors symbolic, because the "storage" is the
  model's computation plus patches, not memory. Consequence: a non-contiguous
  token set such as `p[[3, 9, 14]]` is still an ordinary view (torch would
  copy). **[settled]**

## 4. Modifications, versions, snapshots

- Modifications are **aggregated** into one ordered patch list owned by the
  prompt (the root ref). Views share it by pointer. **[settled]**
- `version == number of patches applied`. **[settled]**
- **Write** appends a patch to the newest version and creates a newer version.
  The snapshot of the view being written through does not matter for writes.
  **[settled]**
- **Read** narrows from the newest version. The version is captured at
  **prefix creation**: the prompt itself is live; the first narrowing from the
  prompt snapshots the current version; deeper narrowings inherit it. So a
  held prefix is an atomic snapshot — every module read from `loc` sees the same
  state. **[settled]**
- Snapshot views, not live views: a reference held across a patch keeps
  returning the pre-patch value. This is forced by laziness, and wanted.
  **[settled]**
- **Self-reference** (`p[x] = p[x] * 2`) is well defined: the operand is read
  at version *v*, the patch creates *v+1*. Because a patch's version always
  exceeds the version of every operand it reads, **cycles are impossible by
  construction**. **[settled]**
- **Overlap and group operations.** A patch applies to a selector region, not
  to units. A read resolves by layering the patches that cover it in version
  order (later wins on the units it covers), vectorized — no per-unit
  iteration. This is the structure of torch's `CopySlices` chain (verified),
  run in the forward direction instead of backward. A group patch is visible to
  a later single-unit read. **[settled]**
- Assignment records a patch; it never writes a value. **[settled]**
- References and patches live for the prompt's lifetime (strong references, no
  weak references; measured ≈1.1 KB per reference). **[settled]**

## 5. Responsibilities pushed to the backend **[settled]**

- Coordinate resolution (selectors → concrete rows in a forward pass).
- Activation-cache keying and the reuse-vs-recompute decision.
- Overlap optimization: dead-patch elimination, compaction of repeated writes,
  coalescing compatible patches into one indexed write, and skipping the base
  forward when a `set` fully covers a read.
- Influential-range optimization (§5a).
- Dependency scheduling between prompts.

## 5a. The influential range, and where hidden states are kept

Agreed on 2026-09-19 and restated by the designer on 2026-11-28; built on
2026-11-28/29 (`witt/sheet.py`, `witt/store.py`, `witt/resolve.py`; the
executor in `witt/execute.py`). Before that an edit made every hidden state of
its prompt be computed again, a second run also kept entries nobody referred
to, and a reference kept a private copy of what it showed.

A *unit* is one token at one layer and one module; an *entry* is the vector
kept for a unit; a *blank* entry is one that is not kept.

- **The rectangular rule.** An edit at token T, layer L can change only the
  units at tokens ≥ T and layers ≥ L: a rectangle in the token × layer grid
  with the edit at its corner (the *influential range*). Everything outside it
  is unaffected. For an edit over several tokens or layers, T and L are the
  smallest; the whole of layer L counts as affected. **[settled]** This
  record carried only the layer axis from 2026-09-19 to 2026-11-28: the builder
  had dropped the token axis with KV-cache reuse (§7), wrongly, since it also
  decides which kept entries stay valid.
- **One store.** Every hidden state that is kept is kept in one place,
  decoupled from the references: a reference holds an address and no numbers
  (§3). **[settled]**
- **A read fills only the entries it refers to**, and of those only the blank
  ones. No read-ahead. Only what is truly referred to or requested is kept,
  never a whole block of the table. **[settled]**
- **One sheet per prompt.** The prompt maintains one virtual table of its
  hidden states, complete as a table of addresses and holding no numbers; a
  reference is instantiated from it. Edits are recorded on that one sheet, at
  the units they change, so every edited unit has its trace; there is no sheet
  per edit or per version. **[settled]**
- **The cache of real numbers is the builder's to design**, on one condition:
  the sheet maps to it efficiently. **[settled]**
- **Group edits are one record**, for the whole region; the trace of a unit is
  looked up from the records, in the order written (§4, "Overlap and group
  operations"). A trace may be **collapsed** when a state runs, provided every
  collapse is correct on its own: each state is resolved from its own records,
  so a reference to an intermediate record is not affected. **[settled]**

As built, the builder's choices within those (the places to push back on):

- **Where an entry is filed.** In its prompt's own tables, at the time of
  the last record that reaches its unit by the rectangular rule
  (`Sheet.filed`). So after an edit the entries outside its rectangle stay
  filled for the edited prompt, and a reference made before the edit still
  finds what it showed (§4). The corner of a record is of the tensor it edits
  (`resid_pre[l]` is `resid_post[l-1]`). **[built]** Until 2026-11-30 entries
  were filed under the token sequence and a global edit number, so that
  prompts with the same text shared them; see "Every prompt owns its tables"
  below.
- **The layout.** See "The index is a position, then an edit" below: one
  table for a sequence, layer and module; within it each edit's version is a
  sorted list of tokens with a vector each. **[built]**
- **Part of an entry** (one number, a feature slice, one attention head, a
  reduction made where the activation lives, such as a norm or selected
  logits): a small read brings the whole entry, and the part, like every later
  part or reduction of it, is worked out from that. Up to 1 MB in one call
  (`execute.WHOLE_BYTES`); more than that, whole rows of logits or a sweep over
  many tokens and layers, and only the part travels and is kept, as that part.
  Still only entries that are referred to: a neighbouring token, layer or
  module is not. **[built 2026-12-24]** Until then a part was always kept as
  that part, and a loop over the numbers of one vector ran the model once for
  each of them.
- **The store is given an index and knows nothing else** (the designer,
  2026-11-29: "The store only cares if the index given is valid and nothing
  else"; "the distinguish of tokens should be managed … outside"). Its key
  has one kind: a number (whose tables), the layer, the module, the part,
  and inside the item the token and the time. It knows nothing of prompts, edits, versions or
  generations; the index is worked out by the sheet (`sheet.Filing`).
  **[settled; built 2026-11-29]**
- **A generation is an instance of its own**, not something kept inside its
  prompt (the designer, 2026-11-29: "we should make all the generations
  independent instances"). In the store: what a generation produced is filed
  under a number of its own; at the tokens of the prompt it started
  from it has the prompt's index, so those vectors are computed and kept
  once. The ids it produced are kept beside the store, not in it.
  **[settled; built in the store 2026-11-29]** In the front end
  `p.generate()` may still be called several times on one prompt, each call
  an object of its own; "one generation at a time" for a prompt and batch
  generation as independent instances are **[settled, not built]**.
- **The index is a position, then an edit** (the designer, 2026-11-30: "first
  refer to specific position, then to its edit", down to the token; a hidden
  state no edit has reached is edit 0). The store has one item for a
  number, layer and module: a table indexed by token and, for one token, by
  edit, the newest first (`store.Table`). The edit is no longer part of the
  key. **[settled; built 2026-11-30]** The builder's choice inside it: the
  vectors of one edit's version are held together in one tensor. One tensor
  for the whole table, sorted by token then edit, was built first and made a
  sweep of 1,000 edited copies of a prompt three times slower (237 to 733 µs
  a variant), since every edit copied the table. **[built]** Since 2026-12-24 the
  layers one read returned are held together as well: one tensor, which the
  tables of those layers point into. The index is as it was; the size limit
  drops such a tensor at once. Filing the 28 layers of the last token of 256
  prompts one by one took longer than running a small model on them.
  **[built]**
- **Every prompt owns its tables; the version is the prompt's own time**
  (the designer, 2026-11-30: "we need … a temporal order of the edits"; "the
  corner record is good"). An edit is one line on its prompt: its corner and
  its time (its place in the order written; edits are only ever appended).
  Nothing is written at the units it reaches. The index of a vector is
  (the prompt's number, layer, module, token, time), with time 0 for a unit
  no edit has reached. **[settled; built 2026-11-30]**
- **A stored vector is valid for the time it is stored at, always**; a unit
  can hold several, one a time (the designer, 2026-11-30: "the stored vector
  is always valid in the edit of where the vector is stored … A place could
  store multiple vectors, correspond to different edit"). A lookup asks for
  one time, the last edit that reaches the unit as of the reference; there
  is no test that makes a stored vector stale. **[settled; as built since
  2026-11-28]**
- **A run ends at the last token its reads depend on** (agreed 2026-12-22):
  the rectangular rule read backwards. A unit at token T, layer L depends only
  on units at tokens ≤ T and layers ≤ L, so the tokens after the last one read
  are not run. Reads at the last token gain nothing. Whole runs remain for
  attention patterns, gradients, trained edit values and monitored generations.
  The layer side of the same rule: a run stops after the deepest layer read,
  on every backend. A serving engine passes the later layers through untouched
  when every request in a batch only reads (agreed 2026-12-22); ordinary
  generation is as it was. Not under tensor parallelism yet. **[settled; built
  2026-12-22]**
- **What an edit's value reads is asked for only when the edited prompt has to
  run** (agreed 2026-12-22). Before, a look at an edited prompt asked for it
  every time, and ran its source again if it was no longer kept. **[settled;
  built 2026-12-22]**
- **A clone takes over only the versions it can read, and does not hold its
  parent** (agreed 2026-12-22). Before, a loop that went on from an edited clone
  each step kept every step's vectors and every prompt. **[settled; built
  2026-12-22]**
- **A clone copies the index and shares the vectors**, changing only when a
  modification is made (the designer, 2026-11-30). `Store.copy` gives the
  clone lines of its own pointing at the parent's tensors; adding tokens to
  a version makes that version the adder's own tensor and leaves the other
  as it was. A tensor counts once towards the size and goes with the last
  index pointing at it. **[settled; built 2026-11-30]**
- **Prompts with the same text no longer share what is kept**: each is its
  own prompt. Consequence of the above, accepted by the designer
  (2026-11-30); it had been built on 2026-09 and widened on 2026-11-28.
  **[settled; built 2026-11-30]**
- **Part of a vector is taken from the whole vector when that is kept.**
  **[built 2026-11-29]** Since 2026-12-24 reductions are too: a norm, a mean, a
  projection, the likeliest tokens (`transforms.of_vector`).
- **Not kept:** what a state on an autograd graph returns, and what a state
  with a trained edit value does. Both run in full, every time. **[built]**
- **Lifetime.** Entries go with their prompt (a vector a clone also points
  at, with the last of them); and, least recently used first, over the size
  limit (`cache_bytes`, 4 GB by default). Old versions of a unit are kept
  until then, whether or not a reference can still read them. **[built]**
- **A reference to an activation, or to a view of one, keeps no numbers**;
  each look reads the store. A value computed from activations keeps its own
  result (§6a). **[built]**
- **The collapse** (`witt/resolve.py`). A record hidden behind a later `set`
  of the same units, whole, is dropped; `set` / `put` / `add` / `scale` / `mul`
  on the same units compose into one `a·x + b`, and the features a `put` holds,
  for each group of tokens with the same trace; single-token records are
  stacked into one write. Edits of other kinds
  stay as steps, in order. Three limits, each from a wrong result found in
  testing: a `set` of a feature slice hides nothing (an edit of another kind in
  between may have read the slice into other features); a scale by zero is not
  a `set`; and a run of records is replaced only when that takes fewer steps.
  The result equals the records applied one by one up to floating-point
  rounding, exactly when only hidden records are dropped. **[built]**
- **A read a `set` decides needs no run**: the entry is filed from the records
  (`resolve.decided`). **[built]**
- **`p.edits` and `place.edits`**: every record of a prompt, and those that
  wrote an activation (its trace), read-only. **[built]**
- The same rule limits computation: a run of an edited prompt may start at
  layer L when the entries entering layer L are kept at every token. Along
  tokens nothing is saved in computation without the attention cache (§7).
  **[proposed, not built]**

## 6. Open and proposed items

- **Lazy mechanism.** **[settled 2026-11-22: (b)]** The designer: "I want to
  create our own type, the smallest unit should be torch tensor alike, but it
  doesn't mean the whole hierarchy should be totally based on torch.tensor."
  The two candidates were:
  - (a) Handle is a meta-backed wrapper `torch.Tensor` subclass intercepted
    with `__torch_dispatch__`: two node kinds (location, operation), shape
    inference free from ATen meta kernels, `isinstance(x, Tensor)` is true.
  - (b) Handle is a plain object intercepted with `__torch_function__`: 4–5 node
    kinds, because `__getitem__` and attribute access never reach torch.
  - Verified facts for (a): a wrapper subclass allocates nothing (a 10⁶×10⁶
    handle costs 0 bytes); 18/18 common interpretability ops record and replay
    correctly; multi-output ops need an output index on the node;
    data-dependent ops (`torch.equal`, `.item()`, `bool()`) fail loudly on meta
    instead of answering wrongly; ~160 µs per recorded op; a tensor subclass
    gets elementwise `__eq__` and identity `__hash__`.
- **Location vs derived value.** **[proposed]** Split into `Activation` (base)
  → `Ref` (location: prompt, selectors, version; `[]` narrows; assignable) and
  `Expr` (derived: op, args; `[]` indexes the result; not assignable). The
  designer's position: a non-prompt reference carries no meaningful selector
  hierarchy. Not confirmed either way.
- **Prompt group** semantics above the prompt level. **[open]**
- **Chat spans** (`chat.user[-1].content`) under strict left-to-right binding:
  a span binds the token axis, so sub-selecting tokens within a span needs its
  own spelling. **[open]**

## 6a. As built (2026-11-16): the builder's choices for the open items

None of these was confirmed by the designer. Each follows from one stated
wish, "used like PyTorch: users not familiar with the framework treat every
activation as a tensor, make modifications and do the inference with few
interfaces", and from the settled items above.

- **Lazy mechanism: (b), one type.** **[built 2026-11-22, on the designer's
  decision above]** `ActivationRef` is a plain class at every depth. torch
  treats it as a tensor through `__torch_function__` (one node per call the
  user wrote); its operators, methods and properties are torch's own,
  forwarded by the class to that one entry point (`x + y` is recorded as
  `torch.Tensor.add`, what a tensor's `+` reports, so one rule covers both
  spellings). Shapes come from meta kernels at the line that writes the
  operation, memoized by argument shape; a ref keeps a shared meta tensor,
  no storage. `[]` binds the next axis until the module is bound and indexes
  the value after: the collision between narrowing and indexing does not
  arise because the two never apply at the same depth. Measured (torch 2.14,
  CPU): a full address 11 µs, a recorded operation 7–11 µs (the subclass of
  2026-11-16: 11 µs and 10–17 µs).
  What a plain type cannot do, and what replaces it: `isinstance(x,
  torch.Tensor)` is false, an optimizer and `nn.Parameter` refuse it (take
  `x.cpu()`, the plain tensor §1 promises); `torch.tensor([a, b])` of scalar
  refs fails (`torch.stack`); `torch.Tensor.sum(x)` called unbound fails
  (`x.sum()`, `torch.sum(x)`). `torch.tensor(x)`, `torch.as_tensor(x)`,
  `np.asarray(x)`, pickling, `torch.save` and einops work.
- **Location vs derived value: one class.** **[built]** A value computed from
  refs is an `ActivationRef` too, of depth `None`: it holds no `Location`, and
  `[]` indexes it. This is the designer's position (a non-prompt reference
  carries no selector hierarchy). Indexing a *place* by tokens, layers (an
  index, a slice, a list of distinct ones), heads or a run of features gives
  a narrower place (§3: selectors stay symbolic), a view that shares edits
  with the ref it came from; any other index gives a value.
- **A place that cannot be read is still a ref.** **[built]** Positions a
  generation will produce (`p[witt.GEN]...`) and a ragged group selection have
  no value, but take every edit computed where the activation is.
- **Observation computes.** **[built]** `print`, `item`, `float`, `bool`,
  `tolist`, `numpy`, `cpu`, `to(device)` compute a value. A value computed from
  activations keeps it; an activation keeps none and reads the store each time
  (§5a; until 2026-11-28 its handle kept a copy, against §3).
  `witt.compute(a, b, ...)` remains for one plan over several. §1's "a
  materialized result is a plain tensor, never a subclass" holds.
- **In-place operations are the edits.** **[built]** §4's "assignment records
  a patch" is extended to PyTorch's whole in-place vocabulary on a place
  (`+=`, `add_`, `mul_`, `zero_`, `copy_`, `x[k] = v`, any `f_` as a set of
  `f(x)`, `inplace=True`, `F.*_`, `nn.init.*`, `out=`); pure methods never
  edit; witt's own edits end in an underscore. The rule is torch's memory
  model: whatever would change `x`'s memory edits the activation. Views
  (basic indexing, `x.T`, `x.view`, `x.detach()`, ... detected as shared
  storage on meta tensors) write through, those of a computed value too
  (2026-12-23); so does a symbolic selection of
  tokens or layers (§3), where torch would copy; a mask or a list of features
  gives a value. The handle
  an edit is made through then shows the newest version (in-place returns
  self), and so do its views; every other handle stays the snapshot §4
  settles, except that an in-place change reads the activation as it is now.
  Numbers taken out (`cpu()`, `numpy()`) of an activation are copies.
- **What a line records** (`witt/frontend/inplace.py`). **[built 2026-12-23]**
  §4 taken at its word, for every spelling:
  - An assignment sets the value its right side has at that line, whatever it
    is made of. `x[...] = x` holds what is there. (Only the assignment Python
    itself adds after an in-place operator, `p[3][5].resid_post += v`, records
    nothing more.)
  - `+=`, `-=`, `*=`, `/=`, `zero_`, `neg_` act while the model runs, at every
    token and layer as it comes, by a number or by a tensor. Any other in-place
    function reads the numbers there are and sets its result.
  - A line changes the entries it names and leaves the others to the model.
    What an address says (tokens, layers, heads, a run of features) is a
    narrower place. Any other part (one feature, a list of them, a mask,
    `x.T[0]`, `x.view(-1)[:5]`) becomes one record on the tokens and layers it
    names, whose value says which features: `add` has 0 at the others, `mul`
    (new) the factor 1, `put` (new) `NaN`, for "left alone". That value is what
    the same call makes of a plain tensor, so no indexing rule is written twice.
    `mul` by a mask and an `add` would say `put` in two steps, but `0 · ∞` is
    `NaN`, and `router_logits[..., experts] = -inf` is a line people write.
  - Checked against plain transformers with hooks, not against the oracle,
    which reads the records and so cannot tell that a line recorded the wrong
    one (`tests/test_meaning.py`: 48 random programs, 24 on groups, 48 through
    views, 64 on computed values against torch).
- **An assignment of a·x + b of the place itself is native.** **[withdrawn
  2026-12-23]** Built on 2026-11-16: `x[...] = x * a + b` was recorded as
  `x *= a; x += b`, to save the run that reads `x`. That is another statement
  (§4: the operand is read at version *v*). Over several layers the edit of
  each layer came on top of the one below: on Qwen3-0.6B,
  `p[3][10:16].resid_post = p[3][10:16].resid_post + v` moved layer 15 by 187
  where the line says 33. And a later edit further down changed the value that
  had been assigned. Such a line reads `x` again, one more run; `x *= a; x += b`
  remains for those who mean it.
- **Prompts with the same tokens share what is kept.** **[withdrawn
  2026-11-30]** Every prompt owns its tables now (§5a); a clone starts with
  its parent's index. Code that makes its prompts afresh in a loop runs each
  one.
- **A computed value is the tensor it holds.** **[built]** Once looked at, a
  value (not an activation) behaves as its plain tensor: in-place operations
  change it, through its views too (until 2026-12-23 `y[0].zero_()` was lost),
  later operations use it as it is; `requires_grad_()` gives that
  tensor, a trainable leaf (what an optimizer takes).
- **Reductions by recognition** (`x @ B.T`, `logits[..., ids]`,
  `log_softmax(-1)[..., ids]`, `topk`, ...) instead of methods. **[built]**
- **Gradients through PyTorch's interface** (`torch.autograd.grad`,
  `backward`, `retain_grad`/`grad`, `no_grad`). **[built]**
- **Prompt group.** **[built]** A ref one level above the roots, with a
  leading member axis: `g[i]` is a prompt,
  `g[:]` addresses every member; reads stack and must agree in shape (ragged is
  an error, never padding); edits apply per member, a value with a leading
  member axis giving row i to member i; a ragged selection can be edited.
- **Chat spans.** **[built]** `c.user[0]` is a `Span` that binds the token
  axis; `span[i]` / `span[a:b]` select within it before binding.
- **Attention sites have a head axis.** **[built]** `attn_z` is (heads,
  head_dim), `attn_pattern` (heads, keys); a head is an index. §2's "module is
  not an axis" is unchanged: this is the module's own trailing shape.
- **Branching.** **[built]** `p.clone()` is a new prompt with `p`'s tokens and
  patches so far (versions are linear per prompt, so a sweep needs branches).
- **Values and parameters.** **[built]** A plain tensor written into an edit
  is used as it was at that line (a later in-place change of it is reported);
  a tensor that requires grad is a parameter, read when the model runs.

## 6b. Brought over from the first version (2026-12-22)

The first version (`TuxTu/Wittgenstein`, the branches `Nostalgia` and, with
chats, `feature/chat-debug`) had chats built message by message, spans of an
answer's reasoning, generations that end at the end-of-sequence token, `step()`,
CHAT mode and the Apple GPU. The designer: "Yes, I want to bring the features
over". That chats and `step()` give new prompts which keep the edits was said
before building; the rest of the rules are the builder's choices, each
**[built 2026-12-22]**.

- **A prompt's tokens never change.** So `p.step()` and `c.add_user(...)` return
  a new prompt, and the one they start from stays as it is, with every
  reference to it. (The first version changed the prompt in place.)
- **A chat is what its template makes of its messages**, always: the tokens of
  `c.add_user(t)` are those of `m.chat` for the longer list. Hence a template
  that leaves the reasoning out of earlier answers takes it out of the new
  chat, and what follows it moves.
- **Edits follow their tokens** (`witt/frontend/carry.py`). An edit is of
  certain tokens; in the new prompt it is on the same ones, wherever they are,
  each with its own row of the value. It goes when its tokens do. Equal tokens
  of different parts are not the same ones: an edit of an unanswered
  invitation (`<|im_start|>assistant`) moves to the end with it, though the
  new message begins with an equal token where the invitation was. The
  selections that are no list of tokens: `witt.ALL` is every token, so the
  new ones too; `witt.GEN` is what the model generates, so the answer that was
  generated under it and what the new prompt generates, not a message somebody
  wrote. One edit can thus become two records. An edit of one token still to be
  generated (`c[len(c) + 6]`) goes to that token of the answer, or with it if
  the answer ended before.
- **What is kept goes along** as far as both prompts have the same tokens from
  the start (the rectangular rule: nothing after a token changes it), and with
  it what was read of the generation that became the answer. Not if that was
  fed states (`latent`): what it computed is not of the tokens it is written as.
- **`stop` is asked for.** A generation has exactly `max_new_tokens` tokens
  unless `stop` is given, as before: shapes are known without running, and
  every member of a sweep has as many. With `stop` its length is known only
  once it has run, so asking for it, or for a position, runs it.
- **A monitor's value may be a function of the generation**: the way to name
  the positions of one that has not ended yet.
- **An attention pattern of such a generation is not watched live**: its width
  is the number of tokens there will be. It can be read afterwards.

## 7. Superseded — do not revive

| idea | why it was dropped |
|---|---|
| `Span × Site` product addressing (the `witt-proto` prototype) | fused layer and module into one object; the hierarchy is the designer's model |
| per-version ref objects / intern dictionary keyed by version | modifications are aggregated on the prompt; refs are views |
| a separate `ActivationSpace` class | the prompt is the root ref and owns the patch list |
| weak references for refs | strong is simpler, the memory is negligible, identity stays stable |
| padding modules to a common width | silent numerical errors |
| module-first ordering (`p.resid_post[3][5]`) | the designer kept `token → layer → module` and disallowed multi-module selectors instead |
| KV-cache / prefix-cache reuse | not a goal under memory constraints |
| plain-object handles of five classes (`Ref`, `Expr`, `Reduced`, `Lens`, `Stacked`; built 2026-10, replaced 2026-11-16) | not used as tensors: `float(x)` refused, `==` was identity, and edit methods shadowed torch's pure ones (`x.add(v)` edited). The plain type itself was not the fault: `ActivationRef` is one |
| a `torch.Tensor` subclass for the bound level, with `Prompt` / `Address` / `Target` as separate classes above and beside it (built 2026-11-16, replaced 2026-11-22) | the hierarchy was no longer one self-similar type (§3), and a list of tokens stopped being a view; the designer wants witt's own type, tensor-like only at the smallest unit |
| `compute`-only materialization, `witt.grad`, readout methods (`project`, `logprob`, `features`, `head`) | each was a second interface for something PyTorch already spells |
| recording an assignment as something cheaper than the value it assigns (`x[...] = a * x + b` as `x *= a; x += b`; `x[...] = x` as nothing; built 2026-11-16, withdrawn 2026-12-23) | another meaning over several layers, and after a later edit further down; speed is the user's to ask for, with `*=` and `+=` |

The `../witt-proto` prototype reflects an earlier iteration (`Span × Site`).
Its backend half — interventions compiled to index operations over a flat
token layout — carries over to this repository; its addressing half is
superseded by this record.
