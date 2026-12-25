# A05 · Edits: one definition, every backend

**Time** 3-4 h · **Track** CPU · **Parts** read, rebuild 3 functions, extend: the `reflect` edit

**Begin** with `python3 tutorial/assign.py start A05`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

An edit, such as a steering vector, an ablation, a subspace removal or an SAE
feature clamp, must mean exactly the same thing on the torch backend, the
reference oracle and inside SGLang's or vLLM's fused residual path. The
framework achieves that by defining each edit once, in `witt/edits.py`, and
making every backend call the definition. This assignment covers that
definition, the checks that guard it, and the full path of a new edit kind
through the layers. It follows the recipe in `docs/framework-design.md` §8.

## Read

1. `docs/framework-design.md` §8, "An edit kind": the recipe you will follow.
2. `witt/edits.py`, all of it: `KINDS`, `ROW_VALUED`, `DEPENDENT`, `READ_ONLY`,
   `ONLY`, `ONLY_ON`, `delta`, `apply`, `site_problem`, `value_problem`.
3. `witt/lowrank.py` and `witt/sae.py` (`editor`, `feature_delta`): how a
   whole intervention travels as one packed fp32 matrix.
4. The in-place methods of `witt.ActivationRef` (`frontend/ref.py`: `add_` … `block_`, `_edit`,
   `_inplace`), `frontend/inplace.py` (which kind, and which entries), and
   `address.write` / `Prompt._patch`: how each becomes one `ir.Patch`.
5. Where backends apply edits:
   * torch: `backends/torch/forward.py::_edit` (out of place);
   * reference: `backends/reference.py::_Request.visit` (in place, plain indexing);
   * engines: `backends/serving/forward.py::apply_plain` and `apply_stream`.
     Read `apply_stream`'s docstring twice. The engine holds the residual stream
     as a pair, *contribution c* plus *residual r*, which its fused add+norm
     kernel adds.
6. `tests/test_runtime_cpu.py::test_stream_kernels_edit_the_sum`.

## Questions

1. Arithmetic is fp32 and the result is cast back to the site's dtype. Why
   not compute in bf16 on a bf16 engine?
2. Why does `apply_stream` handle `set` by writing the target into `c` and
   zeroing `r`, and `scale` and `mul` by scaling both, while the edits that
   add a change (`add`, every `DEPENDENT` one) touch `c` only? Which of the
   two does `put` follow, and where?
3. A `DEPENDENT` edit needs no code in the engine kernels. Why not? What does
   "dependent" mean, and why is its value one packed matrix?
4. `logits` is `READ_ONLY`, and `attn_pattern` takes only `block`. Give the reason for each.
5. Comparing the torch backend with the oracle cannot catch a wrong formula in
   `edits.py`. Why not, and what catches it instead (look at this
   assignment's checks)?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A05
```

blanks `edits.apply`, `edits.delta` and `edits.site_problem`. The module
docstring has every formula, and `tests/tutorial/test_a05_edits.py` states
them as tests. Notes:

* `apply(kind, x, value, scale)` returns rows in `x`'s dtype; `set`, `put`, `add`
  and `mul` take a `(d,)` or `(n, d)` value; `put` leaves a feature alone where
  its value is NaN, bit for bit; dependent kinds are `x + delta(kind, x, value)`.
* `delta` dispatches on kind. Reuse `lowrank.delta` and `sae.feature_delta`;
  don't restate them.
* `site_problem` returns the reason as a string (or None); the compiler, the
  wire validator and the front end all show it to users.

```bash
python3 tutorial/assign.py check A05
```

## Part 2: extend with the `reflect` edit

Spec and acceptance tests: `tests/tutorial/test_a05_reflect.py`.

    reflect        x' = x − 2·(x·Bᵀ)·B        B (k, d) with orthonormal rows

It flips the component along a direction and keeps the rest; applied twice,
it changes nothing. It is a natural companion to `project_out`, which removes
that component. A refusal direction reflected instead of ablated is a common
experiment. Follow the recipe in framework-design §8, layer by layer:

1. `edits.py`: the kind (one `Kind` entry in `KIND`: which kind of value does
   it take?) and its definition. Does its value need a check of its own?
2. `frontend/ref.py`: `ActivationRef.reflect_(directions)`, in place like
   every edit. A place that can only be edited (`p[witt.GEN][5].resid_post`: a
   ref with `_why` set and no `_meta`) is the same class: check that the
   method works there with nothing more (which line of `_edit` would refuse
   it?). Groups apply an edit to every member; check that too.
3. `compile.py`: like `project_out`, any non-zero directions are accepted and
   the compiler sends an orthonormal basis of their span. What does the
   compiler need to know to do that for `reflect` (read `_check_patch` and
   `_lower_patch`)?
4. Backends: which of the three need a change? The acceptance tests include
   the engine kernels on the CPU; run them before you decide. The main
   suite's `tests/test_runtime_cpu.py` tests every row-editing kind against a
   written-out formula: give it `reflect`'s.

```bash
python3 tutorial/assign.py check A05 --all
```

## Going further

Add `reflect` to the oracle comparisons in `tests/test_serving.py`
(`test_edits_match_oracle`) and run that suite on a GPU (A11 shows how). The
engine kernels apply `reflect` on the fused residual path with no new code.
Why does the result still match the oracle, which edits the whole stream?
