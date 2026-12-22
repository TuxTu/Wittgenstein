# A02 · The front end: activations as tensors, edits, versions

**Time** 3-4 h · **Track** CPU · **Parts** read, rebuild 4 functions, extend: `Prompt.find`

**Begin** with `python3 tutorial/assign.py start A02`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

A user who knows PyTorch and nothing of this framework writes
`h = p[-1][20].resid_post`, uses `h` as a tensor, edits it in place, and calls
`p.generate()`. This assignment shows what makes that true. One type,
`witt.ActivationRef`, stands at every depth of `prompt → tokens → layers →
module`: the prompt is the root, each `[]` binds the next axis, and with the
module bound the ref has a shape and a dtype and no storage. It is witt's own
class, not a `torch.Tensor` subclass: torch treats it as a tensor through
`__torch_function__`. Every torch call on it is recorded as a node of a lazy
graph, with its shape checked on the line that writes it. Looking at a value
computes it. An in-place operation appends a patch to a versioned prompt, and
nothing else edits.

## Read

1. `docs/frontend-design-record.md` §3-4, §6a and the last rows of §7, and
   `docs/framework-design.md` §3: one type for the hierarchy, flat views,
   snapshots, "version = number of patches", and the one principle (the code
   behaves as if every line ran at once).
2. `witt/frontend/ref.py`, top to bottom. `infer` and its memo (why not run
   meta kernels every time? the numbers are in the design record §6a).
   `record`. Then the class: the attributes every ref has (`_prefix`, `_loc`,
   `_why`, `_meta`, `_node`, `_value`: which of them does an address, a
   place, an edit-only place and a computed value hold?), `depth`,
   `__getitem__` / `__getattr__` / `__setattr__` (where does "bind the next
   axis" end and "index the value" begin?); what is defined in Python
   (`shape`, `item`, `cpu`, `add_`, ...) and what is forwarded
   (`__getattr__`, `_forward`, `_OPERATORS`, `call`) to `__torch_function__`;
   how that method sorts a call (observe, in place, recorded); and
   `__dlpack__` / `__array__` (who calls them?).
3. `witt/frontend/address.py`: `Location` (`depth`, `read`, `node`, `narrow`),
   the refs it makes (`address_at`, `place`), binding (`bind`, `bind_next`,
   `module`), `view` / `_join` / `advance` (what is a "family"?), `edit`,
   `assign` and `is_current` (what problem does `p[...].resid_post += v`
   pose?), then `narrower` and `stacked` (a place with `_why` set: what can
   it still do?). Back in `ref.py`: `_make_view`,
   `_apply_inplace`, `_through` and `_write_through`: how `x.T[0] = 0` edits
   the activation `x` is a view of (what tells `infer` that `x.T` is a view?).
4. `witt/frontend/roots.py`: `Root` (the ref of depth 0; `_bind` binds
   tokens), `Prompt` (`_token_selector`, `_write`,
   `_keep`, `clone`, `step`), `Generation` (its token axis, and when its length
   is known; `logprob` and `_Replay`), `Span`.
5. `witt/frontend/pushdown.py` (only skim: A06 returns to it), `group.py` and
   `chat.py` (spans from character offsets; `_find`: why is the template run a
   second time, with marks in place of the messages?).
   `carry.py`: what a new prompt takes over from the one it was made from
   (which edits does `c.add_user(...)` drop, and which does it make two of?).
6. `scripts/class_tree.py`'s output, next to the code.

## Try it

```python
p = m.prompt("The Eiffel Tower is in the city of")
a = p[2:5]; a                         # an address: tokens bound, no module yet, no value
h = a[1].resid_post                   # the module bound: used as a tensor; nothing has run
type(p).__mro__, type(a) is type(h) is witt.ActivationRef, [r.depth for r in (p, a, a[1], h)]
isinstance(h, torch.Tensor), h.shape, h._node, h._loc.label()
a + 1                                 # TypeError: an address has no value
x = torch.cosine_similarity(h, torch.randn(m.d_model), dim=-1); x._node   # recorded
x                                     # looking at it runs the model
old = p[3][1].resid_post
p[3][1].resid_post += 1.0; p.version, old._loc.version    # the tensor read before keeps v0
h[1], h[1]._loc.label()               # an index that names a place: a view
h[[0, 2]]._loc.label()                # so does a list of tokens, where torch would copy
y = h[..., 5]; y._loc, y.depth        # one that does not: a value
y; m.last.plan.describe()             # (a gather, here)
torch.nn.Parameter(h.cpu())           # code that needs a real tensor takes the computed value
```

## Questions

1. `p[3]` narrows an address, and `h[3]` indexes a tensor. Both are
   `ActivationRef.__getitem__`, on the same class, yet the two never collide.
   Why not, and which line decides? Why does a partly bound address such as
   `p[3][5]` have no value of its own to index? (framework-design §3)
2. `h = p[-1][2].resid_post`; then `p[-1][1].resid_post += v`. Does `h` see
   the edit? And after `h += v`, does `h`? Point at the lines that decide each.
3. `p[1][2].resid_post += v` is compiled by Python into a `__getattr__`, an
   `__iadd__` and a `__setattr__`. Trace the three calls. Why does it record
   exactly one patch, not two?
4. `torch.tensor(h)` and `np.asarray(h)` never call `__torch_function__`:
   to them `h` is not a tensor but data to convert. What does each call, and
   what would happen without those methods? (Delete them from the class in a
   session and try.) Why do `nn.Parameter(h)` and `torch.optim.SGD([h])`
   refuse `h`, and what do you give them instead?
5. `Generation.__len__` is `max_new_tokens - 1`. Why not `max_new_tokens`?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A02
```

blanks `address.bind_next`, `Location.narrow`, `ref.record` and
`Prompt._token_selector`. Notes:

* `bind_next(pre, key)` takes an address's `Location` (tokens bound by the
  root, perhaps layers) one axis further: layers give another address
  (`address_at`), the module a place (`place`). The
  last-layer modules may skip the layer (`p[-1].logits`). Address errors are
  `SiteError`s, which are `KeyError`s, like a missing key.
* `narrow` decides whether `x[key]` is still a place. One component per axis
  (`axes()`, `_expand`): tokens and layers compose with the selector already
  there (`_compose`), a head or a run of features becomes a slice of the flat
  feature axis (`cols`) with a new trailing shape (`feat`). Anything else
  (a mask, a step, one feature, two lists) returns `None`: the value is indexed.
  A list or an integer tensor of distinct tokens or layers is still a place
  (`ir.Items`): selectors stay symbolic, so `x[[1, 4]].zero_()` edits where
  torch's advanced indexing would have made a copy. A repeated position is
  not a selection, and two lists in one key pair up in torch: both are values.
* `record` turns one torch call into an `ActivationRef`: the shape from `infer`, the
  node an `ir.Apply` over the lowered arguments. A call with several results
  gives the same structure of tensors; a plain result is returned as it is;
  `_DataDependent` means compute now.
* `_token_selector` resolves `witt.GEN`, `witt.ALL`, spans and Python slices
  against the prompt's length (no steps).

```bash
python3 tutorial/assign.py check A02
```

## Part 2: extend with `Prompt.find(text, occurrence=0) -> Span`

Spec and acceptance tests: `tests/tutorial/test_a02_find.py`. Researchers
address tokens by their text ("the tokens of *Eiffel Tower*") far more often
than by index. Chats already find message spans from the tokenizer's
character offsets (`chat.py`, with `Span.covering`); generalize that to any
prompt with text.

Decide before coding:

* A prompt may have been tokenized with or without special tokens. How do you
  get offsets that match its `token_ids` exactly, and what do you do when no
  tokenization does?
* A Chat is a Prompt. What must `find` do so that it works on chats with no
  extra code?

```bash
python3 tutorial/assign.py check A02 --all
```

## Going further

`Span` is a plain selector; `Chat` spans carry role labels. Sketch (no code)
how `witt.monitor`'s text trigger (A12) and `Prompt.find` could share one
"text → token span" function, and what each needs that the other does not.
