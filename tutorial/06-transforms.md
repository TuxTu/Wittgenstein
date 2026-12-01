# A06 · Read transforms: reduce where the activation is

**Time** 3 h · **Track** CPU · **Parts** read, rebuild 3 functions, extend: `entropy`

**Begin** with `python3 tutorial/assign.py start A06`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

A logits row is 150k numbers, while a probe readout is one. Reads are reduced on
the device, before they cross to the host, by *transforms*. There are
projections, gathers, log-probabilities, top-k, SAE encodings and the logit
lens, which chains into any of the others. Like edits, each transform is
defined once (`witt/transforms.py`) and applied by every backend that serves
it.

## Read

1. `docs/framework-design.md` §4 and §8, "A read reduction".
2. `witt/transforms.py`, all of it: the `Transform` dataclass (`then`: a chain),
   the constructors, `width`, `check`, `site_problem`, `apply` (how a lens runs
   in chunks, and why), `translate`.
3. The front end: `frontend/pushdown.py`. No readout methods: torch calls on
   an activation are recognized (`_RULES`) and rewritten into a read with a
   transform (`_read`). Which rules exist, what makes each one exact, and
   what happens to a call no rule covers? Where does a transform that does
   not fit its site fail?
4. Where it runs:
   * torch: `backends/torch/forward.py`: `capture_all` (one transform per
     group of reads), `_reduce_logits` (chunks, checkpointed under autograd),
     `_transform`;
   * engines: `backends/serving/runtime.py`: `_reduce`, `logits_site`, `_lens`;
     and `DeviceTransform` in `serving/forward.py` (why compare arguments by
     identity?).
5. `next_logprob` is special everywhere it appears. Find each place
   (`grep -rn next_logprob witt`) and say why.

## Try it

```python
p = m.prompt("The Eiffel Tower is in the city of")
v, i = p[-1][:].resid_post.lens().topk(3)        # every layer's top-3 guesses, on the device
i                                                 # looking at it runs the plan
m.last.plan.describe()                            # one capture per layer, ~lens>topk3
(p[:, 2].resid_post @ torch.randn(m.d_model)).cpu(); m.last.plan.describe()    # ~project
```

## Questions

1. A projection onto k directions moves d/k times fewer bytes. Where exactly
   are the bytes saved: GPU memory, the device-to-host copy, the store, or all of these?
2. `topk` packs values and indices into one `(n, 2k)` fp32 row. Why fp32
   indices, and up to what vocabulary size are they exact?
3. A lens reads the *whole* residual stream and refuses a feature slice. Why?
4. `next_logprob` at the last position of a generation step needs a token that
   does not exist yet when the forward runs. How does the torch backend handle
   it (`SAMPLED`)? Why can a monitor's live read not be a `next_logprob`
   (`wire.validate`)?
5. Two requests of one batch read with the same SAE encoder. How many encoder
   matmuls run on the engine, and what makes that possible?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A06
```

blanks `transforms.apply`, `Transform.width` and `Transform.check`. The
module docstring has every formula, and `tests/tutorial/test_a06_transforms.py`
states them as tests. Notes:

* `apply` takes the transform's tensors already on the device (`args`), and,
  for a lens, the backend's `lens` function. A lens chunks its rows
  (`LENS_CHUNK`) and applies its `then` to each chunk.
* `check` returns a reason a user can act on (shapes are named), or None.

```bash
python3 tutorial/assign.py check A06
```

## Part 2: extend with the `entropy` reduction

Spec and acceptance tests: `tests/tutorial/test_a06_entropy.py`. The entropy
of each position's next-token distribution, read through the lens at every
layer, is a standard picture of where a model "decides". Computing it on the
device turns a `(layers, vocab)` read into `(layers,)`.

Follow framework-design §8 "A read reduction":

1. `transforms.py`: the kind, its constructor, and `apply`. Which of `width`,
   `check` and `site_problem` need a branch of their own? (Read `OF_LOGITS` and
   `NEEDS_NEXT_TOKEN` first: which of the two describes entropy?) A token with
   probability 0 (logit −inf, e.g. from a logits mask) must add 0, not NaN.
2. `frontend/pushdown.py`: torch has a spelling for it,
   `torch.distributions.Categorical(logits=x).entropy()`, but not one a rule
   can recognize as a single call. So give `witt.ActivationRef` a method, `entropy()`,
   next to `next_logprob()`: of logits or a lens, of a prompt or a group.
3. Backends: do the torch backend or the engines need anything? Check, don't
   assume. The checks run on the torch backend. For the engines, read the
   paths a transform takes (`runtime._reduce`, `logits_site`, and every place
   `next_logprob` is special-cased in `serving/`), and if you have a GPU, run
   `tests/test_serving.py` with an entropy read added (A11 shows how).

```bash
python3 tutorial/assign.py check A06 --all
```

## Going further

Plot `p[-1][:].resid_post.lens().entropy()` for a few prompts on a real model
(`Qwen/Qwen3-0.6B` on the torch engine fits a CPU). Where does entropy drop?
Does it drop at the same layer as `lens().topk(1)` starts to agree with the
final answer (the "settled" test in `examples/monitor.py`)?
