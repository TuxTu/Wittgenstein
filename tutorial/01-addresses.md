# A01 · Addresses: selectors, sites and the IR

**Time** 2-3 h · **Track** CPU · **Parts** read, rebuild 4 functions, extend: boolean masks

**Begin** with `python3 tutorial/assign.py start A01`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

A hidden state is named by an address, `prompt[tokens][layers][module]`. This
assignment covers the vocabulary those addresses are built from: selectors for
the two tensor axes, module names for sites, and the rules that decide which
sites a given model has. Everything downstream (planning, lowering, every
backend) consumes these definitions.

## Read

1. `docs/frontend-design-record.md` §2 (Addressing). Why is the module a
   *scalar discriminator* and not a third tensor axis?
2. `witt/ir.py`, the selector section: `Index`, `Slice`, `Items` (why do they
   carry `is_scalar`?), `sel`, `resolve_layers`, `fmt`. Then the rest of
   the file: `Region`, `Read`, `Value` (`Const`, `Apply`), `Patch`, `Prompt`,
   `Run`. The IR knows nothing about engines, batches or KV caches. Check
   that this is true.
3. `witt/core/sites.py`: `MODULES` in execution order, the aliases
   (`resid_pre`), `ModelSpec` and `from_hf_config` (how MoE layers and hybrid
   attention layers are found from a config), `missing`, `check_site`,
   `canonical`.
4. `witt/errors.py`: why does `SiteError` also derive from `ValueError`?
5. `tests/test_arch.py` and the tests named in `assign.py` for A01.

## Try it

```python
from witt import ir
from witt.core.sites import ModelSpec, canonical
ir.sel(slice(-3, None)), ir.sel([4, 1]), ir.resolve_layers(ir.Slice(-2, None), 6)
canonical(5, "resid_pre")
from transformers import AutoConfig
ModelSpec.from_hf_config(AutoConfig.from_pretrained("models/tiny/qwen3_next"))   # hybrid layers
```

## Questions

1. `resid_pre[L]` and `resid_post[L−1]` are the same tensor. Why does the
   compiler canonicalize to one of them before any backend sees the address,
   and what would go wrong if two backends hooked both?
2. `resolve_layers` is cached (`lru_cache`) and `ir.Items` refuses duplicates.
   Give the reason for each.
3. A token selector's negative index counts from the end *of the prompt*,
   not of the run. Find where that is decided, and say why the end of the
   run would be a bad reference point.
4. `ModelSpec.missing` makes `mlp_act` absent on MoE layers and `attn_z` on
   linear-attention layers. Why is that better than returning an empty
   tensor for them?
5. Before this tutorial, `p[torch.tensor([True, False, True])]` silently read
   positions 1, 0 and 1. Why did that happen, and why is "silently" the worst part?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A01
```

blanks `ir.sel`, `ir.resolve_layers`, `sites.canonical` and
`sites.check_site`. Their docstrings, the dataclasses and the tests describe
the behaviour. Notes:

* `sel` maps what goes in brackets to a selector: ints (numpy ints too),
  slices (no step), lists/tuples/ranges, integer tensors (a 0-d one is one
  position, as in torch). An empty list selects nothing, like `3:3`. It refuses
  bools, boolean masks, floats and anything else, with a `TypeError` (or
  `ValueError` for a stepped slice).
* `resolve_layers` must raise `SiteError` for a layer the model lacks, and for
  a selection that names no layer or one layer twice (`[0, -6]` in a 6-layer
  model).
* `check_site` should give the specific reason (`only at layer 0`, `only at the
  last layer`, `out of range`, and `ModelSpec.missing`'s reasons), because
  users read these messages.

```bash
python3 tutorial/assign.py check A01
```

## Part 2: extend with boolean masks as selectors

Do this part after A02's rebuild: masks reach the front end through
`Prompt._token_selector` and `address.bind_next`, which A02 asks you to write. Branch
it from your A02 branch (`git switch tutorial/a02 && python3
tutorial/assign.py start A01 --extend-only`) or, if you skip A02, from
`engine-neutral` after reading A02's page.

Spec and acceptance tests: `tests/tutorial/test_a01_masks.py`. In short, a 1-D
boolean mask as long as the axis it binds selects its True positions. That
covers the token axis of a prompt, of a generation (its computed positions)
and of a replay, plus the layer axis. A wrong length is a `ValueError` where it is
written, and an all-False mask selects nothing on the token axis (on the
layer axis it is refused, as any selection of no layer is).

Design it before coding:

* `ir.sel` cannot know an axis's length, but its callers can. Who knows the
  token axis's length (`roots.py`), and who knows the layer axis's (`address.py`)?
* Find one place for the conversion so the three callers share it.
* A generation's token selector is relative to its generated positions. Where
  does the offset `P` get added?

```bash
python3 tutorial/assign.py check A01 --all
```

## Going further

Negative positions in `Items` are resolved against the prompt length in
`compile.token_positions`. Could a mask-based selection over a generation
`g[mask]` ever need one? Write a test that would catch it if it did.
