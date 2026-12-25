# A07 · The executor and the store: stages, what is kept, materialize

**Time** 3-4 h · **Track** CPU · **Parts** read, rebuild 4 functions, extend: a dry run

**Begin** with `python3 tutorial/assign.py start A07`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

The executor turns a plan into backend calls and backend results into the
tensors the user asked for. It runs each stage as one batched call per
backend and lowers each state only after its dependencies have produced their
values. Hidden states that were computed are kept in one place, the store,
and a run returns only the entries that are blank there. It is where laziness
pays off: what was computed once is not computed again.

## Read

1. `docs/compile-interface.md` §5, and `docs/framework-design.md` §4a.
2. `witt/sheet.py`, top docstring, then `Sheet.corner` and `Sheet.filed` (the
   rectangular rule: which edit a unit is filed under).
3. `witt/store.py`, top docstring, then: `Capture`, `_lacks`, `_select`,
   `Table`, `Store.blank`, `fill`, `read`, `copy` / `drop`, `evict`. Then
   `Filing` in `witt/sheet.py`: `adopt` / `forget` / `copy` (whose an entry is),
   `_filed` and `_labels` (a read split by where its entries are filed).
4. `witt/execute.py`, top docstring, then: `LiveReads`, `Outcome`
   (`gradients`: how a probe becomes a gradient), `Executor.evaluate` (why is
   the garbage collector paused?), `_evaluate`, `_blank`, `_run_stage`,
   `_request` (three ways a state becomes a request: plain, a replay, a kept
   sample replayed as a prefill), `_decide`, `_keep`, `_reader`; then
   `materialize`, `evaluate_value`, `_meet`.
5. `witt/loading.py` and `witt/backends/__init__.py::open_backends` (which
   backends exist, and when the torch backend is built: `OnDemand`); then
   `witt/frontend/model.py`: `Model.__init__` (it is handed its backends),
   `_evaluate` (the lock), `compute`, `_grad` / `_backward`, `_outputs`, and
   the weak dictionaries `_live` / `_gens` (when is what a prompt kept
   dropped?).
6. `witt/backends/base.py`: the protocol a backend implements.

## Try it

```python
p = m.prompt("The Eiffel Tower is in the city of")
witt.compute(p[1:4][2].resid_post); m.last.executed, m.last.reused
witt.compute(p[2][2].resid_post);   m.last.executed, m.last.reused     # answered from the store
witt.compute(p[3:6][2].resid_post); m.last.executed                     # runs: token 5 alone is asked for
g = p.generate(4); g.token_ids
witt.compute(g[:][1].resid_post);   m.last.executed                     # a replay of the sample
```

## Questions

1. Why is a state immutable, and what does that buy the store? (A state is
   `(prompt, version, run)`; what happens to a prompt's patch list over time?)
2. A named generation is "sampled once". Where is the sample kept, and what
   happens when you ask for a new read of a generation that already ran?
3. Differentiable results are never kept. Why would keeping them be wrong,
   even when the values are equal?
4. `Store.evict` runs between calls, never during one. What could go wrong if
   a running plan's entries were dropped (`test_a_small_cache_never_drops_what_a_running_compute_reads`)?
5. `_meet` moves operands to one device and dtype. When do two operands of one
   `Apply` arrive on different devices?
6. An entry is filed under its prompt's tokens and "the last edit that reaches
   its unit". After `p[5][3].resid_post += v`, which entries of `p` are still
   found, and which are blank? Why can a clone of `p` find them, but a prompt
   that continues a generation cannot share with anything?
7. `p[:3][1].resid_post` is read, then `p[2:4][1].resid_post`. What does the
   second run return, and where do the numbers of token 2 come from?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A07
```

blanks `_select`, `_lacks`, `Store.evict` and `evaluate_value`. Notes:

* `_select(capture, positions, what, layers=None)`: the capture's rows at those
  positions, in the order asked. A request for exactly the captured range
  returns the capture's own tensor (no copy). Missing positions are a
  `CompileError` that names them. A capture of several layers is (layers, tokens,
  width); `layers` names which of them, as numbers of its first axis.
* `_lacks(capture, positions)`: the positions the capture has no row for, as
  `Positions` (a range when they are one), or None when it has them all. This
  is what a run is then asked to return: nothing that is kept is asked again.
* `Store.evict`: least recently used first (`_used`), while over the limit, never
  the last one. What one read returned goes at once, whichever tables point into
  it (`_remove`).
* `evaluate_value`: each node once per stage (`memo`); with `detach=True`,
  one detached tensor per node, shared by every program of the stage. No
  recursion: a value accumulated in a loop (`total = total + x`) is as deep
  as the loop is long, and the checks evaluate one 20,000 operations deep.

```bash
python3 tutorial/assign.py check A07
```

## Part 2: extend with a dry run, `Model.plan(*values)` and `witt.plan(*values)`

Spec and acceptance tests: `tests/tutorial/test_a07_dry_run.py`. Before running
a 10,000-variant sweep on an engine, you want to see what it would run: how
many stages, which states go to the torch backend, and what each captures.
Planning is pure (A03), so a dry run is possible. Provide it without
duplicating `_evaluate`'s inputs.

```bash
python3 tutorial/assign.py check A07 --all
```

## Going further

Add the plan's size to the dry run's output: the number of requests per
backend per stage, and the bytes of captured rows each would return (widths
come from `ModelSpec.width` and `Transform.width`). Check your byte estimate
against `m.last` after computing.
