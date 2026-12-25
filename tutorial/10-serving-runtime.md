# A10 · The serving runtime, on the CPU

**Time** 4 h · **Track** CPU · **Parts** read, rebuild 3 functions, extend: a kernel benchmark

**Begin** with `python3 tutorial/assign.py start A10`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

Inside SGLang or vLLM, a witt request shares each forward pass with other
users' traffic. The runtime must find its rows in the flat batch, apply its
edits in place on the engine's own tensors, including the fused residual path,
and capture its reads without stalling the GPU. It must never raise into the
engine. The engine-neutral half of that is `witt/backends/serving/`, and all
of it can be exercised on the CPU. This assignment covers the runtime's hot
path, its data plane, and the engineering rules that keep an in-engine plugin
safe.

## Read

1. `docs/sglang-integration.md`: §1 (the mechanism), §3 (request lifecycle and the data plane) and §5 (the failure model, for Q1);
   `docs/framework-design.md` §5, "Serving engines" (the two tables).
2. `witt/backends/serving/runtime.py`, the module docstring: the lifecycle of one
   request, the "hard rule" and "no silent skips". Then `Runtime._load` /
   `_upload` (programs onto the device, shared values uploaded once),
   `begin_forward` (plan in plain integers; a decode step like the last one is
   not planned at all), `plain_site`, `stream_pre`, `stream_post`, `_enter`
   (why "once per forward, on the full batch"?), `read`, `_take` (whose rows wait,
   and for what?), `end_forward` (one device-to-host copy per dtype and width,
   one event), `finish_many`, `_collect`, `Sender` (what leaves before the end?).
3. `witt/backends/serving/forward.py`: `RequestState`, `LoadedRead` (of one layer
   or several), `OpGroup` (`finalize`: slices or gather/scatter), `ReadGroup`,
   `plan_request`, `build_plan`, `places` (where in the copied tensors a read's
   rows are), `Steady` and `Tape` (what many decode steps alike share),
   `apply_plain`, `apply_stream`.
4. `witt/backends/serving/hooks.py`: `Binding`, `join`, the in, out and fused hooks.
5. `witt/backends/serving/store.py` and `client.py`: bundles, `Rows` (what every
   result travels as), `joined`; `prepare`, `Arrivals`, `answer_logprobs`.
6. `tests/test_runtime_cpu.py`, and `tests/test_serving_hooks.py`, which
   builds a vLLM-shaped decoder from scratch and runs the real runtime on it.

## Questions

1. "Nothing here may raise into the engine." Find three places that enforce
   it, and say what a failure turns into instead.
2. Planning happens "on the CPU in plain integers". Why is a host-to-device
   index tensor in the hot path a performance bug? (The monitoring work hit
   exactly this: see the "Live reads" bullet in `docs/sglang-integration.md`.)
3. A decode step like the one before it is not planned again (`Steady`), and none
   of its edits and reads is looked at. What ends that, and why does it look at
   positions after all?
4. Two requests in one batch read `resid_post[10]` with the same projection
   basis. How many gathers, matmuls and device-to-host copies does that cost
   per forward? And if both read it at every layer?
5. `joined` keeps the latest row of a recomputed position. When does an
   engine recompute positions of a running request?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A10
```

blanks `forward.apply_stream`, `forward.plan_request` and `store.joined`.
Notes:

* `apply_stream(c, r, g)` edits the stream `S = c + r` through its parts:
  `set` makes `c` the target and zeros `r` (so the fused fp32 add is exact),
  `put` does that at the features where its value is a number, `scale` and `mul`
  scale both, every other kind changes `c` only. Both paths are
  needed: slices (`g.use_slices`) and gather/scatter (`g.rows`, `g.values`).
* `plan_request(s, row0, pos0, n, op_specs, read_specs)` appends the request's
  share of the forward to the two dicts, keyed so that compatible work of
  different requests lands in one group. The docstring gives the entry shapes,
  and `build_plan` shows how they are consumed.
* `joined(pieces, blocks, several)`: a read from its pieces, each one a block's
  number, the first of its rows there at each of its layers, and the position
  ranges they are at (`Rows.add`; `_piece` takes one out). In position order, and
  in memory of its own. (Why? `Store.take` says.) Recomputed positions keep their
  latest row. `several`: the read is of several layers, and they come first.

```bash
python3 tutorial/assign.py check A10
```

## Part 2: extend with a kernel benchmark

Spec and acceptance tests: `tests/tutorial/test_a10_bench.py`. Write
`scripts/bench_kernels.py`, which times both paths of `apply_plain` over
segment counts and lengths and reports where gather/scatter starts to win.
Then use it to evaluate `SLICE_MAX_SEGMENTS = 8` and `SLICE_MIN_AVG_ROWS = 32` in
`forward.py`: sweep segment counts and segment lengths around both thresholds.
Write two paragraphs in your answers file: what you measured, and whether you
would change the thresholds. Measure on the CPU now; A11 asks you to add the
GPU numbers (the thresholds are for the GPU, so the CPU answer is provisional).
Measurements decide, not intuition. On the GPU, remember that kernel launches
are asynchronous: what must the timer wait for?

```bash
python3 tutorial/assign.py check A10 --all
```

## Going further

`end_forward` groups captures by `(dtype, width)` into one copy each. Write a
CPU test with three requests whose reads have two different widths and
assert that exactly two host buffers are made. Where can you observe that
without changing the runtime's code?
