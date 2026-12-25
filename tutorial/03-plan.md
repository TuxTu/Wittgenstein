# A03 · The compiler, part 1: `plan()`

**Time** 3-4 h · **Track** CPU · **Parts** read, rebuild 4 functions, extend: identical states run once

**Begin** with `python3 tutorial/assign.py start A03`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

`witt.compute(a, b, c)` may involve a dozen prompts, their patch lists,
generations, replays and gradients. `plan()` turns that into states (one
backend request each), stages (one batched call per backend each) and
captures (what each request must read). It is a pure function. Everything it
decides is visible in `Plan.describe()`, and every address is validated
before anything runs.

## Read

1. `docs/compile-interface.md` §1-2.
2. `witt/compile.py`, top docstring, then in this order: `StateKey`, `State`
   (`torch_only`, `on_torch`, `computed_limit`), `_Coverage`, `Plan`,
   `plan()`, `_Planner` (`state`, `close`: how the planner finds states it was
   not asked for), `_stages`, `_mark_differentiable`, `_ride_along`,
   `_check_computed`, `capture_keys` / `capture_name`, `_add_capture`,
   `_check_patch`.
3. `tests/test_compile.py`: each test is one rule of the plan.

## Try it

```python
# in a witt_python session, with m loaded as in A00. plan() is the compiler's
# own entry point (witt.plan, a public dry run, is A07's extension).
p, q = m.prompt("The Eiffel Tower is in the city of"), m.prompt("The Colosseum is in the city of")
p[-1][2].resid_post = q[-1][2].resid_post
g = p.generate(4)
from witt.compile import plan
print(plan(m._prompts, [p[-1].logits._node, g[:][3].resid_post._node],
           runs=[], spec=m.spec, known_runs=m._runs.values()).describe())
w = torch.zeros(m.spec.hidden_size, requires_grad=True)
r = m.prompt("The Louvre is in the city of"); r[-1][1].resid_post += w
print(plan(m._prompts, [r[-1][3].resid_post._node], runs=[], spec=m.spec).describe())
```

## Questions

1. A state is keyed `(prompt, version, run)`. Why is the version part of the
   key, and why do two reads of `p` at versions 1 and 2 never share a state?
2. "Reads snapshot existing versions, so the graph is acyclic by
   construction." Explain why, then explain why `_stages` checks for cycles
   anyway.
3. A generation's state is never differentiable, even when a patch value
   requires grad. What does a user do to get gradients through a generation,
   and which code makes that possible (look at `Generation.logprob`)?
4. `_ride_along` merges a prompt-only state into a generation of the same
   version. What does that save, and why is a state that reads `attn_pattern`
   never merged?
5. `_check_computed` refuses a read of position `P + n − 1` from a run of `n`
   new tokens. Why is that position never computed?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A03
```

blanks `_stages`, `_Coverage._positions`, `_mark_differentiable` and
`_ride_along`. Notes:

* `_stages`: topological levels (a state's level is one more than its deepest
  dependency's), with a `CompileError` naming a state on a cycle.
* `_Coverage._positions`: a `Positions` that covers the union of the reads: the
  union itself, as a range when contiguous and a list otherwise; when any read
  is open-ended, the range from the first position on (more than the union:
  the run decides where it ends).
* `_mark_differentiable` walks stages in order, so a dependency's flags are known
  first. It sets two: `parametric` (a patch value requires grad, here or in a
  state this one reads: the caller trains that tensor, so the result is never
  cached) and `differentiable` (parametric, a gradient read, or a read of a
  differentiable state; and only when `enabled`, which is off under
  `torch.no_grad()`).
* `_ride_along` must merge coverage, move dependencies, record the alias and
  rewrite other states' dependencies on the merged state.

```bash
python3 tutorial/assign.py check A03
```

## Part 2: extend so that identical states run once

Spec and acceptance tests: `tests/tutorial/test_a03_dedup.py`. Sweeps often
create the same prompt many times, for example a fresh base prompt per
variant. Two prompt-only states with the same tokens and the same patches
compute the same activations. Keep one, and alias the others to it, the way
ride-along does.

Decide before coding:

* What makes two states "the same"? Tokens, and patches compared how? (Patch
  values can be tensors that require grad, or reads of other states.)
* Which states must never be merged (look at what ride-along skips, and why)?
* The executor reads aliased values through `Plan.resolve`. What else must
  change when a state disappears from the plan?

```bash
python3 tutorial/assign.py check A03 --all
```

## Going further

With your extension, count `len(m.last.executed)` for
`witt.methods.patching.activation_patching` on a 10-token prompt over every
layer. Then explain why it barely changes: which states in that method are identical?
