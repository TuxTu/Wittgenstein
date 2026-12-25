# A11 · Serving engines on the GPU: SGLang and vLLM

**Time** 4-6 h · **Track** GPU (one MIG slice is enough) · **Parts** read, GPU lab, extend: `min_p` on both engines

## Goal

The runtime from A10 is engine-neutral. This assignment covers the two thin
adapters that put it inside real engines. SGLang loads it as a plugin, and
vLLM as a worker extension. You will run the engine suites, trace one request
through an engine, and finish A08's `min_p` so that it reaches both engines'
samplers.

## Read

1. `docs/framework-design.md` §5, the adapter table: what differs by engine,
   row by row.
2. SGLang: `docs/sglang-integration.md`; `witt/backends/sglang/plugin.py`
   (the module docstring's table of hooks, `SGLangRuntime`, `_layout`: from
   `ForwardBatch` to `(first row, first position, rows)` per request, the graph
   gates, `_stage_prepare`, `_final_norm`, `register`);
   `witt/backends/sglang/__init__.py` (`SGLangBackend.execute`: bundle, `rid`,
   `cache_salt`, `ignore_eos`, results in `meta_info`).
3. vLLM: `docs/vllm-integration.md`; `witt/backends/vllm/plugin.py`
   (`VLLMRuntime`, `WorkerExtension`, `install`: the wrapped
   `execute_model`, `EagerKernels`, `OwnTables`);
   `witt/backends/vllm/__init__.py` (`extra_args`, `collective_rpc("witt_take")`).
4. `witt/backends/serving/graph.py`: decode graphs with edits and reads in
   them, recorded while the engine serves; `graphs.py` beside each `plugin.py`
   records one with the engine's own code. What is fixed when a graph is
   recorded, and what is written before each replay, so that one graph serves
   other vectors, other tokens and other requests?
5. `scripts/check_hooks.py`: every engine internal witt relies on, checked
   at setup. When an engine upgrade breaks witt, this is what fails first.

## Lab

On Berzelius, from the repository root (`source scripts/env.sh` first; set
`WITT_SERVING=vllm` and run `scripts/setup.sh` once more for vLLM):

```bash
python3 tutorial/assign.py check A11                    # prints the job command; then, e.g.:
sbatch -q devel --gpus=1 -t 30 -o logs/a11-%j.out --wrap "python3 tutorial/assign.py check A11 --gpu"
WITT_SERVING=vllm sbatch -q devel --gpus=1 -t 30 -o logs/a11-vllm-%j.out \
    --wrap "python3 tutorial/assign.py check A11 --gpu"
```

The checks run the engine's oracle comparisons (`tests/test_serving.py`) and
the decode-graph suite (`tests/test_engine_graphs.py`) on the tiny qwen3. The full matrix, every family on
both engines and both configurations, is `scripts/test_families.sh` (see the
README). A job runs the tree as it is when the job *starts*: don't switch
branches while one is queued (`assign.py` prints the commit it checked). If
`sbatch` asks for an account, add `-A <your project account>`.

Then trace requests through an engine. `scripts/trace_request.py` sends three
steered generations straight to the backend, as `tests/test_serving.py`
does, with witt's DEBUG log on, and prints each request's manifest (`res.meta`):

```bash
sbatch -q devel --gpus=1 -t 20 -o logs/trace-%j.out \
    --wrap "source scripts/env.sh && witt_python scripts/trace_request.py"
sbatch -q devel --gpus=1 -t 20 -o logs/trace-eager-%j.out \
    --wrap "source scripts/env.sh && WITT_GRAPH_AFTER=never witt_python scripts/trace_request.py"
# and both again with WITT_SERVING=vllm exported first
```

1. How many forwards did each request take part in, and how many ran eagerly
   or inside CUDA graphs (`forwards`, `eager_forwards`, `graph_forwards`)?
   Which forward is always eager, which decode steps still are in the first
   request but not in the third, and why are they all with
   `WITT_GRAPH_AFTER=never`?
2. `runtime_totals` counts since the engine started, for every request:
   how many times was the device plan built, and how many times reused? How
   many graphs were recorded, and why does the second request need its own?
3. Do the same on vLLM and write down the differences, including what
   `graph_bypasses` counts on each engine.

## Questions

1. SGLang carries the witt id in the request id; vLLM in
   `SamplingParams.extra_args`. Why can't vLLM use its request id? (Look at
   what each engine guarantees about request ids.)
2. Every instrumented request gets a unique `cache_salt`. What would go wrong
   with the prefix cache without it? (`test_prefix_cache_never_serves_or_stores_patched_state`)
3. Requests are submitted with `ignore_eos` and exactly `max_new_tokens`.
   Which part of the framework depends on knowing a run's length before it
   runs?
4. Until the graph for its kind of edit is recorded, a request with edits
   takes its steps off the engine's compiled path. What does such a step cost
   the 63 plain requests in the same batch? And a step in the recorded graph?
   (`test_clean_requests_after_edits_are_unaffected` checks correctness; what
   about speed?)
5. A next-token log-probability read is answered from the engine's own
   logprobs, not by the runtime (`client.prepare`, `answer_logprobs`). Why is
   that both faster and exact?

## Part 2: extend so that `min_p` reaches both engines

A11 builds on A08's `min_p`. Either start from your finished A08 branch:

```bash
git switch tutorial/a08 && python3 tutorial/assign.py start A11 --extend-only
```

or from the main branch with A08's reference applied:

```bash
git switch engine-neutral && python3 tutorial/assign.py start A11 --extend-only
python3 tutorial/assign.py solution A08 --apply && git commit -qam "A08 reference"
```

A08 made each engine's `_sampling` (`witt/backends/sglang/__init__.py`,
`witt/backends/vllm/__init__.py`), the one place where witt's `Sampling`
becomes the engine's parameters, refuse `min_p > 0`. Replace each refusal with
the translation: SGLang's sampling-parameter dict and vLLM's `SamplingParams`
both take `min_p`. The spec is `tests/tutorial/test_a11_min_p_engines.py`.

Taking the parameter is not the same as agreeing on what it means. The
definition is `Sampling`'s (A08): min-p after top-k and before top-p, the
nucleus taken over what min-p left. Where an engine's sampler does something
else, or cannot do it, `_sampling` keeps refusing that case, with a
`BackendError` that says why and what to use instead, rather than sample from
another distribution under the same name. The spec expects two such refusals,
both on SGLang: `min_p > 0` together with `top_p < 1` (vLLM must accept that
request), and `min_p > 0` on an engine in SGLang's deterministic mode, which
seeded samples need (`docs/guide.md` §4). Find the reason for each in SGLang's
sampler before you write them.

```bash
sbatch -q devel --gpus=1 -t 30 -o logs/a11x-%j.out --wrap "python3 tutorial/assign.py check A11 --extend --gpu"
WITT_SERVING=vllm sbatch -q devel --gpus=1 -t 30 -o logs/a11x-vllm-%j.out \
    --wrap "python3 tutorial/assign.py check A11 --extend --gpu"
```

The change is a few lines per engine. The work in this part is verifying it:
the torch backend applies min-p after temperature and top-k. Find, in each
engine's sampler, the order in which it applies temperature, top-k, top-p and
min-p, and say whether witt's three backends agree. Where they differ, write
the test that would show it.

## Going further

Run `scripts/bench_kernels.py` (your A10 benchmark) on the GPU and add the
numbers to your A10 answer: do the slice thresholds hold where they were meant
to? Then run `scripts/bench_bare.py` on both engines: the engine alone, witt
with nothing edited, and witt with edits and reads, in the recorded graphs and
(`WITT_GRAPH_AFTER=never`) without them. Explain the numbers in terms of what
you read in A10.
