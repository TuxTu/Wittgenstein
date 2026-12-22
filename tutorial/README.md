# Wittgenstein from the inside: a tutorial in fourteen assignments

This repository is a working research framework: read, edit and differentiate
the hidden states of language models, on SGLang, vLLM or PyTorch. The
tutorial takes you through all of it, one layer per assignment, the way a
software-engineering course hands students a real codebase. You read a
layer, answer questions about its design, rebuild functions that were taken
out, and add a feature that the main line does not have. Checks tell you when
you are done.

You will come out knowing where every concept is defined, why each layer
exists, how a value written as `p[-1][20].resid_post` becomes a hook inside an
inference engine and comes back as a tensor, and how to extend any layer
without breaking the others.

## What you need

* Python and PyTorch at the level of writing a training loop; git branches.
* A transformer's anatomy: residual stream, attention, MLP, norms, logits.
  Mechanistic interpretability vocabulary (activation patching, steering,
  logit lens, SAEs) helps; the assignments explain what they use.
* For assignments A00 to A10, A12 and A13: a CPU. Berzelius's login node is enough.
  For A11, and to run the serving-engine suites: one GPU (a MIG slice is enough).

## How an assignment works

Every assignment is one page in this folder. Begin with `assign.py start`:
it makes your branch and blanks the functions you will rebuild, so what you
then read shows their contracts, not their answers. Then:

1. **Read and answer.** A guided reading list (files, functions, in order)
   and a few questions about the design. Write your answers in
   `tutorial/answers/AXX.md` on the assignment's branch; the instructor's key is
   `tutorial/answer-key.md` (don't open it until you've answered).
2. **Rebuild.** `start` replaced some functions' bodies with
   `raise NotImplementedError`, keeping their signatures and docstrings. You
   write them again until the checks pass.
3. **Extend.** A feature the framework lacks, specified by its acceptance tests
   in `tests/tutorial/`. Read the test file first: it *is* the spec.

```bash
python3 tutorial/assign.py list              # the assignments
python3 tutorial/assign.py start A05         # branch tutorial/a05, functions blanked, committed
python3 tutorial/assign.py check A05         # the rebuild checks
python3 tutorial/assign.py check A05 --extend
python3 tutorial/assign.py check A05 --all   # both: what "done" means
python3 tutorial/assign.py solution A05      # the reference extension, when you are done (or stuck)
python3 tutorial/assign.py targets           # every assignment's rebuild functions
```

`start` needs a clean working tree. It makes the branch `tutorial/aXX` from
where you are, blanks the rebuild functions and commits that as
"Tutorial AXX: start". `start AXX --extend-only` makes the branch without
blanking anything, for doing Part 2 on its own; `--base <commit>` starts the
branch somewhere else than where you are. Start each assignment from
`engine-neutral` (or your course's main branch), not from the previous
assignment's branch, unless its page says otherwise (A11 builds on A08; A01's
extension is best done after A02's rebuild, see its page). Checks run on the CPU against a tiny random-weight checkpoint
(`models/tiny/qwen3`; `--family gpt2` and so on picks another). A run takes
20 seconds to a few minutes.

**Honor code.** The reference implementation of every rebuilt function is one
`git diff engine-neutral` away. Looking at it teaches you nothing. Look after
the checks pass, and compare. The code you read early also holds functions
that *later* assignments blank: `assign.py targets` lists them all. Read
their docstrings, not their bodies, until you get there.

**Where things go.**

* Answers: `tutorial/answers/AXX.md`, committed on `tutorial/axx`. A00 has
  no rebuild: `start A00 --extend-only` makes its branch. To see them all
  later, `git show tutorial/a05:tutorial/answers/A05.md`.
* Your own tests (the pages' "Going further"): `tests/tutorial/test_mine_axx.py`.
  The fixtures are in `tests/conftest.py`: `fm` is the front-end model on the
  fp32 torch backend, `torch32` that backend, `oracle` the reference backend,
  `tokenizer` the tiny model's tokenizer. Run them with
  `python3 tutorial/assign.py check AXX --pytest tests/tutorial/test_mine_axx.py`.
* "Try it" snippets: one interactive `witt_python` session per page (starting
  the container costs ~15 s), after `source scripts/env.sh`, with `m` loaded
  as in A00.

**What a check runs.** `check` prints the branch and commit it tests. It runs
the course's container (`scripts/env.sh`), or `$WITT_TUTORIAL_PYTHON` if you
set it. A GPU job tests the tree as it is when the job *starts*.

## The map

```
 A02  frontend/      Model · ActivationRef at every depth (roots: Prompt / Chat / Generation / PromptGroup) · monitor (A12)
        │  every torch call on a ref with its module bound records an IR node (ref._node)
 A01  ir.py          Prompt · Patch · Region · Read · Value · Run         core/sites.py (A01)
        │  plan(): which states run, in which stages, on which backend
 A03  compile.py     plan · _Planner · _stages · _ride_along
        │  lower(): one state as canonical, absolute, concrete ops and reads
 A04  compile.py     lower · _split          wire.py  Positions · WireOp · WireRead · validate
        │                                    edits.py (A05) · transforms.py (A06): one definition each
 A07  execute.py     Executor: stages, batching per backend, cache, materialize
        │  Backend.execute(requests, on_rows)
 A08  backends/torch        differentiable, batched, hooks on transformers models
 A09  backends/reference    the fp32 oracle the others are tested against
 A10  backends/serving      engine-neutral runtime: kernels, plans, store, client
 A11  backends/sglang, vllm adapters: where the runtime meets each engine's forward pass
 A13  methods/              research recipes written on the public API
```

Every Python module is covered by at least one assignment:

| module | assignment |
|---|---|
| `witt/ir.py`, `witt/core/sites.py`, `witt/errors.py` | A01 |
| `witt/frontend/ref.py`, `address.py`, `roots.py`, `group.py`, `chat.py`, `carry.py`, `interop.py` | A02 |
| `witt/compile.py` (plan) | A03 |
| `witt/compile.py` (lower), `witt/wire.py`, `witt/packing.py` | A04 |
| `witt/edits.py`, `witt/lowrank.py`, `witt/sae.py` | A05 |
| `witt/transforms.py`, `witt/frontend/pushdown.py` | A06 |
| `witt/execute.py`, `witt/frontend/model.py`, `witt/loading.py` | A07 |
| `witt/backends/torch/`, `witt/core/arch.py`, `witt/backends/base.py` | A08 |
| `witt/backends/reference.py`, `tests/conftest.py` | A09 |
| `witt/backends/serving/` | A10 |
| `witt/backends/sglang/`, `witt/backends/vllm/`, `serving/graph.py` | A11 |
| `witt/frontend/monitor.py`, live reads end to end | A12 |
| `witt/methods/`, `examples/` | A13 |

## Order

```
A00 ─ A01 ─ A02 ─ A03 ─ A04 ─┬─ A05 ─┬─ A08 ─ A09 ─ A10 ─ A11
          (A01 part 2 after   └─ A06 ─┴─ A07 ─ A12 ─ A13
           A02's rebuild)
```

| | assignment | hours | parts |
|---|---|---|---|
| [A00](00-setup.md) | Setup and a tour of the layers | 1-2 | tour |
| [A01](01-addresses.md) | Addresses: selectors, sites and the IR | 2-3 | rebuild, extend: boolean masks |
| [A02](02-frontend.md) | The lazy front end | 3-4 | rebuild, extend: `Prompt.find` |
| [A03](03-plan.md) | The compiler, part 1: `plan()` | 3-4 | rebuild, extend: identical states run once |
| [A04](04-wire.md) | The compiler, part 2: `lower()`, the wire format and the resolver | 3-4 | rebuild, extend: one write for the same value |
| [A05](05-edits.md) | Edits: one definition, every backend | 3-4 | rebuild, extend: `reflect` |
| [A06](06-transforms.md) | Read transforms | 3 | rebuild, extend: `entropy` |
| [A07](07-executor.md) | The executor and the store | 3-4 | rebuild, extend: dry-run `witt.plan` |
| [A08](08-torch-backend.md) | The torch backend | 4 | rebuild, extend: `min_p` sampling |
| [A09](09-oracle.md) | Testing against an oracle | 3-4 | rebuild, write a test that catches planted bugs |
| [A10](10-serving-runtime.md) | The serving runtime, on the CPU | 4 | rebuild, extend: kernel benchmark |
| [A11](11-engines.md) | Serving engines on the GPU | 4-6 | GPU lab, extend: `min_p` on SGLang and vLLM |
| [A12](12-monitor.md) | Live monitoring | 3 | rebuild, extend: regex triggers |
| [A13](13-capstone.md) | Capstone: a research method | 4-6 | rebuild, extend: steering sweep; your own method |

## Grading

| | weight | how |
|---|---|---|
| rebuild | 35% | `check AXX` passes |
| extension | 35% | `check AXX --extend` passes; the change is in the layers the page names, and nowhere else |
| answers | 20% | against `answer-key.md`: the reasoning, not the wording |
| code | 10% | review against the house rules below |

## House rules (what review looks for)

These are the rules the framework itself follows (`docs/framework-design.md` §8):

* **One definition per concept.** What an edit does lives in `edits.py`, a
  reduction in `transforms.py`, a site in `core/sites.py`. Backends call
  those definitions; they never restate them.
* **Each layer knows only the one below.** The front end never sees a
  backend; a backend never sees a prompt object.
* **Errors where they are written.** A bad address fails at the bracket; a bad
  value at the patch; a bad program before anything runs. Messages say what
  to do instead.
* **No silent skips.** Work that was planned and did not run fails its
  request, loudly.
* **Tests against definitions, not against themselves.** Two backends that
  share a bug agree. Compare to formulas (A05, A06) and to an independent
  oracle (A09).

## For instructors and maintainers

`python3 tutorial/assign.py selftest` checks every assignment against the
current code, in a scratch copy of the tree. For each assignment:

* its checks pass;
* blanking each rebuild function alone makes them fail, so no function goes
  unchecked;
* its extension checks fail without the reference solution and pass with
  it, together with the rebuild checks;
* for A09, the reference test passes on the real code and catches every
  planted bug.

Run it after changing the framework. A renamed function, or a check that no
longer covers what it should, shows up here first. `--gpu` also runs A11
(inside a GPU allocation). The assignments are defined in one table,
`ASSIGNMENTS` in `assign.py`. To add one, add an entry and a page, put its
checks in `tests/tutorial/test_aXX_*.py`, put its reference solution in
`tutorial/solutions/`, and run `selftest AXX`.
