# A08 · The torch backend: hooks, padding, sampling

**Time** 4 h · **Track** CPU · **Parts** read, rebuild 3 functions, extend: `min_p` sampling

**Begin** with `python3 tutorial/assign.py start A08`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

The torch backend runs wire programs on a transformers model, in batches,
and is the only backend that keeps autograd graphs: gradients with respect to
edit values (steering vectors, learned interventions) and to activations
(attribution). It must also agree with the oracle at every site, in padded
batches, while generating. This assignment covers how it hooks a model, maps
absolute positions to rows of a left-padded batch, edits out of place, and samples.

## Read

1. `docs/framework-design.md` §5, "Torch backend".
2. `witt/core/arch.py`: `Anchor` kinds (`in`, `out`, `linear`; `fused` is
   for engines), the HF layouts (pre-norm, sandwich, post-norm, GPT-2),
   `resolve`, `find`, `hook_linear` (why patch `F.linear` for routers?).
3. `witt/backends/torch/__init__.py`: the module docstring (out-of-place
   edits, `component' = op(residual + component) − residual`), `_install`
   (which sites are structural and why), the hooks `_layer_in`, `_layer_out`,
   `_component`, `_inner`, `_final_norm`, `_knockout`, `_pattern`; then
   `execute` (batching by gradient and length), `_run_batch`, `_generate`
   (prefill segments, decode loop, the KV cache), `sample`, `_hand_over`;
   checkpointing (`_wrap`, `_recompute`).
4. `witt/backends/torch/forward.py`: `Forward` (`apply`, `observe`,
   `capture_all`, `collect`), `plan`, `segments`, `PlannedEdit` /
   `PlannedRead`, `Stop` (when is the rest of the model skipped?).

## Questions

1. Autograd forbids editing in place a tensor that was saved for backward.
   Show where the torch backend clones, and why one clone per site is enough
   for any number of ops there.
2. `resid_mid` has no module that returns it. Derive
   `component' = op(residual + component) − residual`, and say for which edit
   kinds `op(component)` alone would give the same answer.
3. Request b, left-padded by `pad_b` in a batch of width T: in the prefill,
   which flat row holds its absolute position p? In a decode step?
4. A differentiable request cannot generate. Why not, and what does the
   framework do instead for latent RL?
5. `_forward` switches to eager attention when an attention pattern is read
   or edited. Why can fused attention kernels not serve them?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A08
```

blanks `forward.plan`, `sample` and `TorchBackend._component`. Notes:

* `plan(windows, reqs, pads, prefill, feedback, device, unembed, lens)`:
  `windows[b] = (first flat row, first absolute position, row count)`. Edits and
  reads become `PlannedEdit` / `PlannedRead` with flat rows (use
  `Positions.window`). Row-valued edits take their value rows. `next_logprob`
  reads get the following token ids: the next input token in a prefill,
  `SAMPLED` when it will be sampled after this forward, −1 when unknown.
  Feedback ops go through `_plan_feedback`.
* `sample`: greedy at temperature 0; else temperature, top-k, then top-p, then
  `torch.multinomial` with the backend's generator.
* `_component(i, module, stream)` returns the forward hook of a block output
  (`attn_out`, `mlp_out`). It edits and reads the component, then, for
  `resid_mid`, edits and reads the stream through the formula above.

```bash
python3 tutorial/assign.py check A08
```

## Part 2: extend with `min_p` sampling

Spec and acceptance tests: `tests/tutorial/test_a08_min_p.py`. Min-p sampling
keeps the tokens whose probability is at least `min_p` times the most likely
token's. It is a common default for sampling at high temperature, and
rollouts for latent RL use it.

How a generation samples is one value, `witt.Sampling` (`witt/ir.py`). It is
the definition: its fields, what each means and in which order the cuts
apply (its docstring), and which values are valid (`__post_init__`, so a bad
value fails where `generate` is written). Every layer between the user and a
sampler carries that value without looking inside it:

```
frontend  Prompt.generate / PromptGroup.generate → Generation    makes the Sampling
IR        ir.Run.sampling
compiler  State.sampling (sample_as)                              carried unchanged
executor  _request → BackendRequest.sampling
backends  torch: sample                                           samples with it
          SGLang, vLLM: _sampling                                 translates it for the engine
```

A new sampling parameter is therefore work at the two ends of that path:

1. **The definition.** A field of `Sampling`, its range, and its place in the
   order of cuts. The spec fixes it: min-p after top-k, before top-p, and the
   nucleus is taken over what min-p left, renormalized.
2. **The way in.** The `generate` keyword, on a prompt and on a group.
3. **Where sampling happens.** The torch backend samples in this process, in
   `sample`: the arithmetic goes there. The serving engines sample in their own
   processes, with their own samplers, and witt only hands them parameters, in
   each engine's `_sampling`. Passing min-p to them is A11. Until then,
   `_sampling` must refuse `min_p > 0` with a `BackendError` that says what to
   do instead (the torch engine, or A11): an engine that dropped the parameter
   would sample from another distribution than the one asked for, and nothing
   would say so. (The oracle, `backends/reference.py`, decodes greedily and
   refuses any other sampling, so it needs nothing.)

`grep -rnw sampling witt` shows the value's path: where it is made, carried
and read. If your change reaches the IR, the compiler or the executor, the
parameter is not travelling inside the value: that is the copy-paste through
every layer that `Sampling` exists to avoid.

```bash
python3 tutorial/assign.py check A08 --all
```

## Going further

`sample` builds a `(B, V)` probability matrix even when one row needs top-p.
Profile a decode step with 64 requests on Qwen3-0.6B on the CPU and decide
whether sorting only the rows that need it is worth the extra code.
