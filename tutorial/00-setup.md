# A00 · Setup and a tour of the layers

**Time** 1-2 h · **Track** CPU (login node) · **Parts** setup, tour, questions

## Goal

Get a working copy, its runtime and the tiny test checkpoints, and run one
value through every layer of the framework by hand, so that the later
assignments each zoom into a layer you have already seen.

## 1. Setup

Everything runs from a serving engine's official container image under
Apptainer (Berzelius runs glibc 2.28; SGLang's wheels need 2.34). The CPU
assignments use the same container: it has PyTorch, transformers and pytest.

```bash
git clone <the course repository> witt-engine && cd witt-engine
git switch engine-neutral

# Where your caches go (Hugging Face, Triton...): project space, not $HOME (20 GiB quota).
export WITT_CACHE=/proj/<project>/users/$USER/.cache
mkdir -p "$WITT_CACHE"

# The image: pull your own (13 GB), or point at a shared one.
export WITT_SIF=/path/to/shared/sglang-v0.5.22.sif     # or: see the README's `apptainer pull`
scripts/setup.sh                                        # your overlay venv, .venv-sglang (a few minutes)

source scripts/env.sh                                   # defines witt_python
HF_HUB_OFFLINE=0 witt_python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B')"
witt_python scripts/make_tiny.py                        # models/tiny/<family>: 12 random-weight checkpoints
#   (or link a shared copy instead: ln -s /path/to/witt-engine/models models)
python3 tutorial/assign.py check A00                    # passes when all of the above works
```

`make_tiny.py` writes one small checkpoint per architecture family (6
layers, hidden size 256, the real layer structure: attention, MoE routing,
hybrid layers, norm placement). Every check runs on one of them, on the CPU,
in seconds. Put `export WITT_CACHE=...` and `export WITT_SIF=...` in your
shell profile; `assign.py` sources `scripts/env.sh` itself when the Python
you call it with has no torch.

## 2. The tour

Read, in this order:

1. `README.md`, then `docs/framework-design.md` §1-2: the three research workloads
   that drive every decision, and the layer diagram.
2. `docs/guide.md`, "Addressing" through "Generation": what a user writes.
3. `tests/tutorial/test_a00_tour.py`: one patch and one read carried by hand
   through the front end, the IR, `plan()`, `lower()`, the wire format and the
   executor. Every later assignment opens one of these steps.
4. Print the front end's class tree, and keep the output open while you read A02:

   ```bash
   witt_python scripts/class_tree.py
   ```

Then try it on the tiny model:

```python
# witt_python, in the repository root
import torch, witt
m = witt.load("models/tiny/qwen3", engine="torch", dtype=torch.float32, device="cpu")
p = m.prompt("The Eiffel Tower is in the city of")
q = m.prompt("The Colosseum is in the city of")
h = q[-1][2].resid_post                          # used as a torch.Tensor; nothing has run
print(h.shape, h.norm())                         # the shape is known; looking at the norm runs q
p[-1][2].resid_post = h                          # an edit: p is now at version 1
g = p.generate(4)
a, b = witt.compute(p[-1].logits.topk(3)[1], g[:][3].resid_post.norm(dim=-1))    # one plan for both
print(m.last.plan.describe())                    # what ran: stages, states, captures
print(m.last.timings)
print(g.text)
```

The weights are random, so the text is nonsense; the structure is real.

## 3. Questions

Answer in `tutorial/answers/A00.md`.

1. `docs/framework-design.md` names three workloads. For each, name the one
   requirement it adds that the others do not.
2. Run the snippet above. How many stages and how many states does the plan
   have, and why that many? Which state did the prompt read
   `p[-1].logits` end up in, and why not in its own?
3. In `test_a00_tour.py`, `lower()` produces an op at position `len(p) - 1`,
   while the user wrote `p[-1]`. Which layer turned −1 into an absolute
   position, and why must the wire format hold absolute positions only?
4. No front-end module builds or imports a backend: `witt/loading.py` opens
   them (`witt.load`) and hands them to the `Model`, which gives them to an
   executor. What does the front end hand the executor when you compute, and
   what does the executor hand a backend? (Neither is an `ActivationRef`,
   which a `Prompt` is too.)
5. `x.cpu()` and `witt.compute(x)` return a plain `torch.Tensor`, while the
   activation `x` is a `witt.ActivationRef`: witt's own type, used as a tensor
   but not one (`isinstance(x, torch.Tensor)` is False).
   `docs/frontend-design-record.md` §1 records the decision. Give its reason
   in one sentence.

## Done when

`python3 tutorial/assign.py check A00` passes and your answers are written.
