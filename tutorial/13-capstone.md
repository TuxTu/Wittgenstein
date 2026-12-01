# A13 · Capstone: a research method on the public API

**Time** 4-6 h (+ your own method) · **Track** CPU, a GPU for real models · **Parts** read, rebuild 1 function, extend: a steering sweep, then your own method

**Begin** with `python3 tutorial/assign.py start A13`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

The layers exist to make research code short, correct and fast. `witt/methods/`
holds recipes from recent papers written only on the public API: references,
patches, `compute`, `grad`, `generate`. This assignment rebuilds one of them,
adds a new one, and ends with a method of your own. Its rule: a method builds
its variants lazily and computes them together, so that the compiler can batch
everything: one `compute` per round of work (a method that chooses its next
variants from numbers it computed needs one per round; attribution needs one
`grad`).

## Read

1. `docs/research-recipes.md`: the map from papers to recipes.
2. `witt/methods/patching.py`: `activation_patching`, `attribution_patching`
   (one forward and backward for every site at once), `path_patching`.
3. `witt/methods/steering.py`: `fit_steering` (supervised, on the torch
   backend), `reinforce_steering` (rollouts on the engine, replays with
   gradients: one lazy graph).
4. `witt/methods/directions.py`, `probes.py`, `verbalize.py`, `reasoning.py`:
   skim for the pattern: build, then one `compute`.
5. `examples/circuits.py`, `examples/latent_rl.py`, `examples/monitor.py`.

## Questions

1. `activation_patching` over T tokens and L layers builds T·L patched prompts.
   How many backend calls does it make on the engine, and how many
   forward passes does the clean run cost? (Use `m.last` after a run.)
2. Why must the metric return a *lazy* value? What would happen to batching if
   it called `witt.compute` inside?
3. `attribution_patching` is first-order. On which kinds of sites is the
   estimate known to be poor, and how would you check it against
   `activation_patching` using these two functions?
4. `reinforce_steering` samples on the engine and differentiates on the torch
   backend. Where does the sample cross from one to the other, and why is it
   never resampled during the replay?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A13
```

blanks `activation_patching`. It must be one `compute` over the clean metric,
the corrupt metric and every variant (`tests/tutorial/test_a13_methods.py`
counts the calls), and it must return a `PatchingResult` of shape (tokens, layers).

```bash
python3 tutorial/assign.py check A13
```

## Part 2: extend with a steering sweep in one plan

Spec and acceptance tests: `tests/tutorial/test_a13_sweep.py`. Where to steer
and how hard is the first question of every steering experiment:
`steering_sweep` answers it for a grid of layers × coefficients in one
batched plan.

```bash
python3 tutorial/assign.py check A13 --all
```

## Part 3: your own method

Pick a method from a paper you care about that `witt/methods/` lacks, for example:

* **direct logit attribution**: each layer's `attn_out` and `mlp_out`
  projected on the unembedding direction of a logit difference;
* **causal scrubbing**, or **interchange interventions** over a dataset of
  prompt pairs;
* **steering-vector transfer**: a vector fit at layer l, applied at l ± k;
* a **probe-guided monitor**: report while generating when a linear probe's
  score crosses a threshold (A12).

Write it in `witt/methods/`, with a docstring citing the paper, a test on the
tiny model in `tests/test_methods.py`, and an example in `examples/` that
runs on a real model. Then present it: what it computes, how many backend calls
it makes and why, and what the compiler batched for you.

## Going further

Profile your method on Qwen3-0.6B on the torch engine and on SGLang
(`m.last.timings`). Is the time spent planning, lowering, in the backend,
or materializing? Which layer would you optimize first, and how?
