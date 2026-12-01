# A09 · Testing against an oracle

**Time** 3-4 h · **Track** CPU · **Parts** read, rebuild 2 functions, write a test that catches planted bugs

**Begin** with `python3 tutorial/assign.py start A09`, from `engine-neutral`. It blanks the functions you will rebuild, so the reading below shows you their contracts (signatures and docstrings) and not their answers.

## Goal

How do you know an engine plugin that edits SGLang's fused residual path
in place is right? You compare it with something simple enough to be
obviously right. Here that is the *reference backend*: one request at a time,
plain indexing on the full residual stream, fp32, HF transformers. This
assignment covers the oracle, the methodology around it (tolerances, MoE
routing pins, what an oracle cannot catch), and the writing of a test that
finds real bugs.

## Read

1. `witt/backends/reference.py`: the module docstring (what it shares with the
   other backends, and what it deliberately does not), `_Request` (`visit`:
   ops, then reads, then feedback sinks), `ReferenceBackend` (`_install`,
   `_hook`, `execute`, `_execute_one`: prefill plus a one-token decode loop),
   `_check_supported` (why refuse instead of approximating?).
2. `tests/conftest.py`: `oracle`, `torch32`, `fm`, `fp32_close` (why relative
   to the scale of b?), `natural_pins` and `strictly_ordered_bf16` (read the
   docstring: why MoE comparisons pin the router's choice), `everywhere`,
   `at`.
3. `tests/test_reference.py` (the oracle against transformers itself),
   `tests/test_torch_backend.py::test_matches_oracle_at_every_site`,
   `test_padded_batch_equals_single_requests`.
4. `tests/tutorial/mutants.py`: three bugs, planted in the torch backend's
   own code. Read only the docstring for now.

## Questions

1. Both the torch backend and the oracle call `edits.apply`. Name one bug
   comparing them can catch and one it cannot. What catches the second kind?
2. Why does the oracle run one request at a time with a manual decode loop,
   instead of batching or calling `generate`?
3. `_Request.visit` uses `x.view(...)`, not `reshape`. Why would `reshape`
   make the oracle unreliable?
4. In an MoE model, a bf16 engine and the fp32 oracle can route a token to
   different experts. Why does that make the comparison meaningless for that
   token, and how does `natural_pins` fix it without changing what is tested?
5. `fp32_close` bounds `max |a − b|` by `tol · (1 + max |b|)`. Why is an
   elementwise absolute tolerance wrong for activations of real models?

## Part 1: rebuild

```bash
python3 tutorial/assign.py start A09
```

blanks `_Request.visit` and `_Request.result`. You are rebuilding the
ground truth, so be stricter than anywhere else. Fail loudly rather than
return something plausible.

* `visit(site, x)`: for this forward's window (`self.pos0`, `self.n`), apply
  the site's ops in order (on the feature slice, value rows aligned by
  `Positions.window`), then capture reads (absolute positions, fp32, on the
  CPU), then fill feedback buffers. Record that the site was visited.
* `result(limit)`: per read, the captured chunks concatenated in position
  order, cut at the computed limit.

```bash
python3 tutorial/assign.py check A09
```

## Part 2: write a test that catches planted bugs

Write `tests/test_student_oracle.py`: one or more tests that compare the torch
backend (`torch32`) with the oracle (`oracle`) on wire programs. They must
pass on the real code and fail on each mutant in `tests/tutorial/mutants.py`:

| mutant | the planted bug |
|---|---|
| `padding` | a left-padded request's prefill rows ignore its padding |
| `resid_mid` | an edit of the stream inside a layer edits only the component joining it |
| `read_before_edit` | at an inner site (attn_z, mlp_act, …), reads see the value before the edits |

```bash
python3 tutorial/assign.py check A09 --extend
#   == your test on the real code: passes
#   == mutant padding            caught
#   == mutant resid_mid          caught
#   == mutant read_before_edit   caught
```

Don't read the mutants' code until your test catches them, and don't copy
an existing test. Reason from the bug's description to the program that
exposes it. For `resid_mid` in particular, think about which edit kinds give
the same answer either way.

## Going further

Design a fourth mutant that your test does *not* catch, then extend the test
until it does. Add the mutant to `mutants.py` and to A09's `mutants` list in
`assign.py`, and run `assign.py selftest A09`.
