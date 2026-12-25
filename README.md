# Wittgenstein

Read, edit and differentiate the hidden states of language models, as tensors,
at engine speed. An activation is used as a `torch.Tensor`: every torch operation works
on it, an in-place operation on it edits the model's run, and looking at a
value runs what it needs as one batched plan: on a serving engine (SGLang or
vLLM) for forward passes and generation, on a differentiable PyTorch backend
where gradients are needed.

```python
import torch, witt

m = witt.load("Qwen/Qwen3-8B", engine="sglang")      # or "vllm", or "torch"
p = m.prompt("The Eiffel Tower is in the city of")
q = m.prompt("The Colosseum is in the city of")

h = p[-1][20].resid_post                            # used as a tensor: last token, layer 20
print(h.norm(), torch.cosine_similarity(h, q[-1][20].resid_post, dim=0))

p[3][:14].resid_post = q[3][:14].resid_post         # activation patching: an assignment
p[:, 16].resid_post += 4 * v                        # steering: an in-place add
print(p.generate(16).text)                          # inference, with both edits
paris_vs_rome = p[-1].logits[paris] - p[-1].logits[rome]      # two numbers leave the device
(g,) = torch.autograd.grad(paris_vs_rome, p[:, :].resid_post) # attribution: one forward + backward

w = torch.zeros(4096, requires_grad=True)           # latent RL: rollout + replay
p[witt.GEN][12].resid_post += w
loss = -p.generate(32, temperature=1.0).logprob().sum()
loss.backward()                                     # w.grad

gen = p.generate(64)
for ev in witt.monitor(gen, when=" Paris", h=gen[:][20].resid_post):
    print(ev.step, ev.piece, ev["h"].norm())        # reported while the engine generates

c = m.chat([{"role": "user", "content": "Is Canberra the capital?"}])
c = c.add_assistant(c.generate(4000, stop=True))    # the answer, up to its end
c[c.assistant[0].reasoning][20].resid_post          # the states of its reasoning,
c[c.assistant[0]][20].resid_post += 4 * v           # and of the answer itself, steered
print(c.add_user("Since when?").generate(500, stop=True).text)      # the edit stays on those tokens
```

**Interactive:** `python -m witt MODEL` opens a REPL with the model loaded: type
a prompt to see its tokens, or talk to the model, then read and edit the
activations in Python ([docs/cli.md](docs/cli.md)). Linux, macOS and Windows.
`--tui` gives the same session an input box, a command menu and a running
indicator, in Node.js.

**Read first:** [docs/first-steps.md](docs/first-steps.md) if you know a little Python
and nothing of language models: nine short sections, from the first line to a changed
answer. [docs/manual.md](docs/manual.md), the manual: how to use it, step by
step and with the real output of every example, and how it works inside.
[docs/guide.md](docs/guide.md) is the reference: the same interface, compact and
complete. Worked examples, one per research workflow, run on any supported model:
[examples/circuits.py](examples/circuits.py) (patching, head attribution, path
patching, attention patterns, knockout),
[examples/latent_rl.py](examples/latent_rl.py) (REINFORCE on a low-rank
intervention), [examples/latent_reasoning.py](examples/latent_reasoning.py)
(continuous thoughts through the logit lens), [examples/monitor.py](examples/monitor.py)
(events reported while a generation runs).

| document | contents |
|---|---|
| [docs/first-steps.md](docs/first-steps.md) | the first hour, for someone who knows a little Python; its examples run and are checked |
| [docs/manual.md](docs/manual.md) | the manual: using it, how it works inside, every name; its examples run and are checked |
| [docs/guide.md](docs/guide.md) | the reference: addressing, activations as tensors, edits, generation, gradients, groups, chats, methods |
| [docs/framework-design.md](docs/framework-design.md) | the design: goals, layers, decisions, roadmap |
| [docs/compile-interface.md](docs/compile-interface.md) | IR → plan → wire program; the semantics every backend implements |
| [docs/performance.md](docs/performance.md) | what witt costs: the same runs by the engine alone and through witt |
| [docs/sglang-integration.md](docs/sglang-integration.md) | the SGLang plugin: hooks, architectures, data plane, CUDA graphs |
| [docs/vllm-integration.md](docs/vllm-integration.md) | the vLLM worker extension: wrapped runner, sites, lifecycle, limits |
| [docs/frontend-design-record.md](docs/frontend-design-record.md) | the frontend decisions this builds on |
| [tutorial/README.md](tutorial/README.md) | the codebase as a course: fourteen assignments, one layer each, with checks |

## Layout

```
witt/
  frontend/     Model · ActivationRef: one type from the prompt down to an activation, used as a tensor there
  loading.py    witt.load: opens the backends and hands them to a Model
  ir.py         the IR the frontend lowers to
  sheet.py      a prompt's table of hidden states: its edits as written, the trace of a unit, the rectangular rule
  store.py      the one place hidden states are kept: only what was referred to, filed by the last edit that reaches it
  compile.py    plan() and lower(): states, stages, backend kind, captures
  resolve.py    the edits of one state collapsed into fewer steps that do the same
  execute.py    the executor: stages on the engine and the torch backend; a run returns only what is blank
  wire.py       what backends execute: ops, reads, positions; validation
  edits.py      what each edit does (the one definition every backend follows)
  transforms.py on-device reductions of reads
  sae.py, lowrank.py  packed SAE editors/encoders and low-rank interventions
  packing.py    pickle-free serialization of programs
  errors.py     WittError and its kinds
  core/         sites and model specs · architecture table
  backends/
    serving/    shared by the serving engines: client, store, runtime, kernels, module hooks
    sglang/     SGLang adapter: client · plugin (HookRegistry hooks, stage boundaries)
    vllm/       vLLM adapter: client · worker extension (wrapped V2 model runner)
    torch/      differentiable, batched backend on transformers models (backend, per-forward work)
    reference.py  one-request oracle, for tests
  methods/      activation/attribution/path patching · steering · collection
  cli/          the REPL (`python -m witt MODEL`): terminal, keys, editor, token view, screen
examples/       circuits · latent RL · latent reasoning
scripts/        setup · tests · benchmarks · tiny checkpoints · hook check · job snapshots
tests/          CPU and GPU suites, run per architecture family (tests/tutorial: the course's checks)
tutorial/       the course: assignments, assign.py (start / check / selftest), reference solutions
```

Adding an edit, a read reduction, a site, a model family or a serving engine:
[docs/framework-design.md §8](docs/framework-design.md#8-extending).

## Install

```bash
git clone https://github.com/TuxTu/Wittgenstein
cd Wittgenstein
pip install -e .
```

That is all the PyTorch engine needs (`witt.load(model, engine="torch")`), on a
CUDA GPU, an Apple GPU or the CPU: it takes the first of these there is. For a
serving engine, install this package in the environment that has SGLang or vLLM;
the versions it is tested with are under [Status](#status).

## Setup on Berzelius

SGLang ≥ 0.5.12 ships only glibc-2.34 wheels and Berzelius runs glibc 2.28, so
each serving engine runs from its official image under Apptainer, with this
package in an overlay venv. `WITT_SERVING` (`sglang`, the default, or `vllm`)
picks the image and venv in every script.

```bash
cd Wittgenstein
# 1. The image (13 GB). Keep Apptainer's cache out of $HOME (20 GiB quota).
export APPTAINER_CACHEDIR=/proj/<project>/users/$USER/.cache/apptainer/cache
export APPTAINER_TMPDIR=/proj/<project>/users/$USER/.cache/apptainer/tmp
mkdir -p containers "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
apptainer pull --disable-cache containers/sglang-v0.5.22.sif docker://lmsysorg/sglang:v0.5.22
apptainer pull --disable-cache containers/vllm-v0.32.0.sif docker://vllm/vllm-openai:v0.32.0

# 2. Overlay venv, editable install, entry-point and hook checks (fine on a login node).
scripts/setup.sh
WITT_SERVING=vllm scripts/setup.sh
```

Inside an allocation: `source scripts/env.sh`, then `witt_python your_script.py`.
`env.sh` keeps every cache in project space and sets `HF_HUB_OFFLINE=1`;
download new models on the login node:

```bash
HF_HUB_OFFLINE=0 witt_python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-8B')"
```

## Test

```bash
witt_python scripts/make_tiny.py           # one ~80M-parameter checkpoint per architecture family
scripts/cpu_families.sh                    # the CPU suite per family, one CPU job each
scripts/test_families.sh                   # the full suite per family, one MIG job each
WITT_SERVING=vllm scripts/test_families.sh # the same on vLLM
export WITT_SRC=$(scripts/snapshot.sh)     # jobs run this commit, not the live tree
sbatch -q devel --gpus=1 scripts/test.sbatch                       # Qwen3-0.6B (WITT_TEST_MODEL=...)
WITT_MODELS="models/tiny/qwen3 Qwen/Qwen3-0.6B" sbatch -q devel --gpus=1 scripts/test_matrix.sbatch
sbatch --gpus=2 scripts/test_tp.sbatch                             # tensor parallelism
sbatch -q devel --gpus=1 scripts/bench.sbatch                      # workload benchmarks
sbatch -q devel --gpus=1 scripts/bench_bare.sbatch Qwen/Qwen3-0.6B # the engine alone, and through witt
```

Jobs are charged to your default Slurm account; `SBATCH_ACCOUNT=...` names another.
Another GPU for the family suites: `SBATCH_ARGS="-q devel --gpus=1" scripts/test_families.sh`.

A GPU job runs the whole suite on the torch engine and the serving engine's
default configuration, the frontend suite on the serving engine, and the
engine tests again with overlap/async scheduling, CUDA graphs (and vLLM's
torch.compile) and the prefix cache off.

## What it covers

* **Reads** at every site of every layer, at prompt and generated positions,
  reduced on the device: projections, token log-probabilities, top-k, SAE
  features, the logit lens (tuned or not); attention patterns (on the torch
  backend, whatever the engine).
* **Edits:** PyTorch's in-place operations on an activation (assignment, `+=`,
  `*=`, `zero_()`, any `x.f_()`), and subspace removal, SAE feature clamping,
  low-rank activation-dependent interventions and attention knockout; all
  composable, versioned per prompt, and differentiable where their values
  require grad.
* **Generation** with reads and edits at generated positions, top-p / top-k
  sampling, to a fixed length or up to an end token (`stop`), all at once or a
  token at a time (`p.step()`), and continuous thoughts (the model's own states fed
  back as inputs, `latent=k`). On a serving engine a step without edits or reads is
  the engine's own; one with them runs in a CUDA graph that holds them, recorded
  while it serves.
* **Conversations:** a chat goes on message by message; the tokens of every
  message and of the reasoning behind an answer are spans; edits stay on their
  tokens, and what was computed of them is kept.
* **Monitoring:** any read of a generation reported position by position while
  the engine generates, with the token there, filtered by token, text or any
  test of the values (`witt.monitor`).
* **Gradients** with respect to edit parameters and to activations, by
  `torch.autograd.grad` and `backward()`, through rollout (engine) and replay
  (torch), with per-layer checkpointing.
* **Methods:** activation, attribution and path patching; supervised and
  REINFORCE steering; dataset-scale collection to safetensors shards; and
  recipes from recent papers (`docs/research-recipes.md`): refusal / persona /
  misalignment directions with ablation and layer selection, activation
  capping, activation-oracle injection, Patchscopes, linear probes, the
  Activation Difference Lens, Thought Anchors, MoE expert steering.

## Status

* **Engines:** SGLang 0.5.22 and vLLM 0.32.0 (single GPU and tensor parallel;
  edits and reads in decode graphs on both), transformers 5.19 (one GPU, several
  GPUs, or CPU). On an Apple GPU the PyTorch engine has not been run yet: that
  every operation it uses exists there is checked against PyTorch's own list
  (`tests/test_apple.py`).
* **Architectures:** every SGLang model built on stage boundaries (Llama, Mistral,
  Qwen2/3, Qwen-MoE, Mixtral, DeepSeek MLA, GPT-OSS, Qwen3-Next, and about 120
  more files), plus Gemma 1/2/3, GPT-2 and OLMo 2 through the architecture table.
* **Verified** against an independent fp32 transformers oracle on 12 architecture
  families and real Qwen3, Llama, Qwen2 and Qwen2-MoE checkpoints (see
  `docs/sglang-integration.md` §8); on vLLM, the same suites on the 12 families
  and Qwen3-0.6B (`docs/vllm-integration.md` §6).
* **Not supported:** speculative decoding; pipeline or data parallelism; a client
  on another host than the engine (programs travel through `/dev/shm`).

The first version of Wittgenstein is kept on the branch `Nostalgia`.
