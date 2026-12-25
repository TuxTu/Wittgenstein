# A04 · The compiler, part 2: `lower()` and the wire format

**Time** 3-4 h · **Track** CPU · **Parts** read, rebuild 5 functions, extend: one write for the same value

**Begin** with `python3 tutorial/assign.py start A04`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

The wire format is the boundary between the engine-agnostic compiler and each
backend: plain data, canonical sites, absolute positions, concrete tensors,
serializable without pickle. `lower()` produces one program per state, once
the states it depends on have run. This assignment covers both sides, and the
position arithmetic every backend's hot path uses.

## Read

1. `docs/compile-interface.md` §3-4: the lowering rules and the ten semantic
   rules every backend implements.
2. `witt/wire.py`: `Positions` (range, list, open-ended; `segments` and
   `window`: the *only* way a backend maps a program onto a forward pass),
   `computed_limit`, `keep_latest`, `ranges_index`, `WireOp`, `WireRead` (of
   one layer or several), `WireProgram` (`to_bytes`; `by_layer` and `together`,
   for a backend that reads one layer at a time), `WireResult`, `validate`.
3. `witt/packing.py`: why not pickle? (who would unpickle what, and where?)
4. `witt/compile.py`, from `LATENT_READ` down: `lower`, `lower_ops`,
   `lower_reads`, `_latent`, `_lower_patch`, `_split`, `_orthonormal`, and
   `token_positions` above them.
5. `witt/resolve.py`: what `lower_ops` does with a state's ops before they
   leave. Top docstring, then `resolve`, `_site`, `_visible` (why does only a
   whole `set` hide an earlier op?), `_compose` (the sweep over the tokens, the
   groups, `a·x + b`), `_stack`; `decided` is A07's.
6. The checks: `tests/tutorial/test_a04_wire.py`; in `tests/test_runtime_cpu.py`,
   `test_segments_match_brute_force`, `test_ranges_index_concatenates_ranges` and
   `test_a_position_computed_again_keeps_its_latest_row` (which uses
   `keep_latest`); the `lower` and wire tests in `tests/test_compile.py`.

## Try it

```python
from witt.wire import Positions
p = Positions.list([7, 2, 3, 9]); p.segments(0, 10), p.segments(3, 5), p.window(0, 10)
Positions.range(4, None).segments(10, 3)       # an open-ended edit, one decode step
```

## Questions

1. A decode step of a batch of 64 requests calls `segments` once per op and
   read per request. Why does it return plain integers, not tensors? (Look at
   who calls it, and where: `backends/serving/forward.py`.)
2. An explicit `Positions.list([7, 2, 3])` keeps its order. Why does the order
   matter, and what is `v0` in a segment `(lo, hi, v0)`?
3. `_split` sends a value that is constant along tokens as `(d,)` instead of
   `(n, d)`. Name two costs this saves.
4. `keep_latest` keeps the last row of a repeated position. When does an
   engine compute a position twice?
5. Rule 2 says "at a site, ops apply before reads". Give a research use that
   needs this, and one that would be impossible if it were the other way round.
6. `resolve` drops an op hidden behind a later `set` only when that `set` is of
   the whole width. Build three ops at one site where a `set` of a feature
   slice does *not* hide an earlier op on the same slice. (What may an edit of
   another kind, between them, have done with the slice?)
7. A scale by zero followed by an add is not turned into a `set`. For which
   activations would the two differ?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A04
```

blanks `Positions.segments`, `ranges_index`, `keep_latest`, `compile._split`
and `compile.token_positions`. Notes:

* `segments(pos0, n)`: the part of the positions inside `[pos0, pos0 + n)`, as
  half-open runs `[lo, hi)` of rows relative to `pos0`, ascending, with `v0`
  the value row of `lo`; consecutive positions whose value rows are also
  consecutive form one run.
* `token_positions(sel, prompt_len)`: an `Index` is a one-element
  `Positions.list` (`Positions.__eq__` tells a list from a range); a `Slice`
  a range, empty (`[start, start)`) when its stop is before its start, and
  open-ended when its stop is None; `Items` a list in the order given.
  Negatives count back from the prompt's end, and one before position 0 is a
  `CompileError`. Positions past the prompt are fine (they are generated
  positions; `plan` checks them against the run). Duplicates and empty
  lists: let `Positions.list` refuse them.
* `ranges_index`: concatenated aranges with a constant number of tensor ops
  (no Python loop over elements). Hint: `repeat_interleave` and a cumulative sum.
* `_split` broadcasts the value (as fp32) to the region's `(token?, layer?, d)`
  shape, with torch's right-aligned broadcasting (so a `(2, d)` value on a
  `(3 tokens, 2 layers, d)` region is one row per *layer*), and splits it per
  layer: `(n, d)` when it varies along tokens, `(d,)` when it does not. An
  open-ended token slice has no count. Broadcast to one token there: its value
  must be constant along tokens. Give each layer its own contiguous tensor
  (a clone), but keep tensors that require grad on the graph. Raise a
  `CompileError` that says which shapes did not broadcast.

```bash
python3 tutorial/assign.py check A04
```

## Part 2: extend the resolver with one write for the same value

Spec and acceptance tests: `tests/tutorial/test_a04_same_value.py`. A user who
adds one steering vector at several tokens, one statement a token, records one
edit a statement; `resolve` stacks those single-token writes into one write
with a row a token, which copies the vector once a token. When the writes hold
the same memory, one write over all their tokens, with the vector itself, does
the same and copies nothing. The same happens when a record that cut a broad
write in pieces is later hidden: the pieces hold one tensor and come back
together.

Decide before coding:

* Where in `_compose` do writes of one kind over disjoint tokens exist as a
  list? Which path returns before that point, and when must it not?
* Why "the same memory" (`witt.packing.memory_key`) and not "the same Python
  object"? Look at what `_split` returns for two patches that were given the
  same vector. And why not "equal numbers"?
* `Positions` is a range (perhaps open-ended) or a list. Which unions of
  positions are neither?

```bash
python3 tutorial/assign.py check A04 --all
```

## Going further

`WireProgram.to_bytes` serializes through `witt/packing.py`. Build 1000
variants of a prompt that each add one steering vector at three tokens, one
statement a token, and measure the programs' total size
(`len(program.to_bytes())`, summed) with and without your extension. Then
find where the remaining bytes go.
