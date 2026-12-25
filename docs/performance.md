# What witt costs

The aim is that a run through witt takes the time the engine takes by itself. This
page compares the two: the same prompts, the engine alone and through witt.

How it was measured: Qwen3-0.6B and Qwen3-8B in bf16 on one A100 (40 GB), SGLang
0.5.22 and vLLM 0.32.0 as they are by default, prompts of 128 tokens. Times are in
milliseconds, the median of several runs; in brackets, how much more (or less) than
the engine alone. The engine's own time varies by a few percent from run to run.
Measured on 2026-12-24.

```bash
WITT_SERVING=sglang sbatch -A <account> --gpus=1 -c 8 scripts/bench_bare.sbatch Qwen/Qwen3-0.6B --reps 5
```

## 1. Generating

Each prompt goes on for 128 tokens. "Every token" is those of the prompt and the new
ones.

| 32 prompts | SGLang, 0.6B | SGLang, 8B | vLLM, 0.6B | vLLM, 8B |
|---|--:|--:|--:|--:|
| the engine alone | **426** | **2,111** | **456** | **2,072** |
| through witt, nothing edited | 430 (+1%) | 2,113 (0%) | 457 (0%) | 2,082 (+1%) |
| one prompt token `+= v` | 434 (+2%) | 2,119 (0%) | 479 (+5%) | 2,107 (+2%) |
| every token `+= v` | 434 (+2%) | 2,119 (0%) | 498 (+9%) | 2,177 (+5%) |
| every token `*= 1.1` | 437 (+2%) | 2,122 (+1%) | 499 (+9%) | 2,178 (+5%) |
| one number of every token `= 0` | 440 (+3%) | 2,126 (+1%) | 504 (+10%) | 2,185 (+5%) |
| a direction taken out of every token | 447 (+5%) | 2,132 (+1%) | 509 (+12%) | 2,190 (+6%) |
| every token `+= v`, at every layer | 477 (+12%) | 2,163 (+2%) | 549 (+20%) | 2,230 (+8%) |
| every new token read, at one layer | 452 (+6%) | 2,154 (+2%) | 504 (+10%) | 2,195 (+6%) |
| every token `+= v`, and the new ones read | 455 (+7%) | 2,157 (+2%) | 522 (+14%) | 2,217 (+7%) |
| every new token read, at every layer | 527 (+24%) | 2,363 (+12%) | 606 (+33%) | 2,634 (+27%) |
| the top 5 words of every layer, at every new token | 938 (+120%) | 3,269 (+55%) | 1,001 (+119%) | 3,328 (+61%) |

| 1 prompt | SGLang, 0.6B | SGLang, 8B | vLLM, 0.6B | vLLM, 8B |
|---|--:|--:|--:|--:|
| the engine alone | **273** | **1,659** | **301** | **1,675** |
| through witt, nothing edited | 274 (0%) | 1,658 (0%) | 301 (0%) | 1,676 (0%) |
| one prompt token `+= v` | 287 (+5%) | 1,668 (+1%) | 317 (+5%) | 1,688 (+1%) |
| every token `+= v` | 294 (+8%) | 1,676 (+1%) | 337 (+12%) | 1,740 (+4%) |
| every token `*= 1.1` | 288 (+6%) | 1,669 (+1%) | 331 (+10%) | 1,732 (+3%) |
| one number of every token `= 0` | 288 (+6%) | 1,669 (+1%) | 331 (+10%) | 1,730 (+3%) |
| a direction taken out of every token | 291 (+7%) | 1,672 (+1%) | 336 (+12%) | 1,735 (+4%) |
| every token `+= v`, at every layer | 296 (+8%) | 1,680 (+1%) | 340 (+13%) | 1,744 (+4%) |
| every new token read, at one layer | 286 (+5%) | 1,672 (+1%) | 327 (+9%) | 1,732 (+3%) |
| every token `+= v`, and the new ones read | 295 (+8%) | 1,679 (+1%) | 339 (+13%) | 1,738 (+4%) |
| every new token read, at every layer | 290 (+6%) | 1,679 (+1%) | 332 (+10%) | 1,745 (+4%) |
| the top 5 words of every layer, at every new token | 338 (+24%) | 1,809 (+9%) | 382 (+27%) | 1,869 (+12%) |

* **A step with nothing to edit or read is the engine's own**, compiled and recorded.
  An edit of prompt tokens only is applied while the prompt is read. The steps after
  that are the engine's.
* **A step with something to do** cannot be one the engine recorded beforehand. After
  four of a kind, witt has the engine record one that holds the edits' arithmetic and
  the reads ([how](sglang-integration.md#41-decode-graphs-with-edits-and-reads-in-them)).
  Recording takes 20 to 350 ms, once for each kind of step. Without this, such steps
  take up to six times as long.
* **On vLLM some percent remain.** Its own steps are also compiled by `torch.compile`,
  which merges operations; the ones recorded for witt are not merged. The larger the
  model, the less this is.
* **Reading everything is moving memory.** All layers at 32 × 127 new tokens are
  230 MB for the small model and 1.2 GB for the large one. They go from the GPU to your
  process while the model runs, and are kept there; what you get is a copy of your own.
  If you need a number made from them, ask for that number: `lens()`, `words()`, `topk`,
  one direction (`h @ v`) and the like are worked out on the GPU, and only the result
  travels.

## 2. Reading prompts

Nothing is generated. (An engine by itself always makes a token, so that is what the
first line does.)

| 256 prompts | SGLang, 0.6B | SGLang, 8B | vLLM, 0.6B | vLLM, 8B |
|---|--:|--:|--:|--:|
| the engine alone | **280** | **2,085** | **222** | **1,984** |
| through witt, nothing asked | 295 (+5%) | 2,100 (+1%) | 237 (+7%) | 2,012 (+1%) |
| one token `+= v` | 327 (+17%) | 2,077 (0%) | 305 (+38%) | 2,092 (+5%) |
| the top 5 next words | 353 (+26%) | 2,104 (+1%) | 336 (+52%) | 2,124 (+7%) |
| the last token read, at a middle layer | 269 (−4%) | 1,196 (−43%) | 220 (−1%) | 1,202 (−39%) |
| every token read, at a middle layer | 314 (+12%) | 1,400 (−33%) | 250 (+13%) | 1,348 (−32%) |
| the last token read, at every layer | 393 (+40%) | 2,202 (+6%) | 364 (+64%) | 2,188 (+10%) |
| the top 5 words of every layer, at the last token | 449 (+60%) | 2,256 (+8%) | 443 (+100%) | 2,292 (+16%) |

| 1 prompt | SGLang, 0.6B | SGLang, 8B | vLLM, 0.6B | vLLM, 8B |
|---|--:|--:|--:|--:|
| the engine alone | **9.4** | **19.4** | **8.8** | **18.0** |
| through witt, nothing asked | 10.8 (+15%) | 20.3 (+5%) | 7.9 (−10%) | 18.0 (0%) |
| one token `+= v` | 24.2 (+157%) | 30.0 (+55%) | 23.2 (+164%) | 28.9 (+61%) |
| the top 5 next words | 26.2 (+179%) | 32.5 (+68%) | 25.6 (+191%) | 32.1 (+78%) |
| the last token read, at a middle layer | 17.0 (+81%) | 20.0 (+3%) | 16.2 (+84%) | 19.6 (+9%) |
| every token read, at a middle layer | 17.7 (+88%) | 21.0 (+8%) | 18.6 (+111%) | 20.9 (+16%) |
| the last token read, at every layer | 25.7 (+173%) | 32.6 (+68%) | 25.2 (+186%) | 32.8 (+82%) |
| the top 5 words of every layer, at the last token | 26.6 (+183%) | 33.8 (+74%) | 27.4 (+211%) | 33.9 (+88%) |

* **A run that only reads ends at the deepest layer it needs**, and makes no token. So
  it can take less than the engine alone.
* **A pass over prompts with something to do in it is not compiled**: the engine runs
  the model as it does without its recordings. That is some 10 to 15 ms for each pass,
  whatever the size of the model and however many prompts are in it: much for one short
  prompt, little for many prompts of a large model.
* **Preparing the requests** is Python's work, about a tenth of a millisecond for each
  prompt. With the pass above, that is most of what is left at 256 prompts on the small
  model.

## 3. Whole methods

Qwen3-0.6B, the time of the method as a whole (`scripts/bench.sbatch`):

| | SGLang | vLLM | PyTorch |
|---|--:|--:|--:|
| activation patching: 308 variants of a prompt | 0.40 s | 0.45 s | 0.30 s |
| attribution patching: a run and its gradient | 0.13 s | 0.15 s | 0.13 s |
| a step of RL: 16 rollouts of 16 tokens, replayed with gradients | 0.17 s | 0.20 s | 0.64 s |
| collecting whole vectors, tokens a second | 56,900 | 65,100 | 46,700 |
| collecting 8 directions of each, tokens a second | 65,900 | 69,600 | 48,700 |
| the top 5 words of every layer while generating, tokens a second | 4,589 | 4,156 | 316 |

A method that asks for a gradient runs on the PyTorch engine, whichever is loaded.
The serving engines shine at generation; for a few short prompts they are no faster
than PyTorch, since each request passes through their scheduler (0.3 to 0.5 ms).

## 4. Watching a generation

`witt.monitor` reports values while the text is made (`scripts/bench_monitor.py`:
Qwen3-0.6B, 32 prompts of 128 tokens, 64 new tokens each, one projection at layer 14
at every new token).

| | read at the end | watched | the first report after | the run |
|---|--:|--:|--:|--:|
| SGLang | 242 ms | 250 ms (+3%) | 43 ms | 250 ms |
| vLLM | 266 ms | 271 ms (+2%) | 47 ms | 271 ms |

## 5. The PyTorch engine

It runs the model as transformers does, with hooks. On a CPU, 64 tokens of a very
small model take 1,450 ms by transformers' own `generate`, 1,480 ms through witt,
1,450 ms with every token steered and 1,430 ms with every layer read: the differences
are noise. It has no recorded steps, so generation is much slower than on a serving
engine: use it on a laptop, and where you need gradients.

## 6. When your program is slow

Most often it asks for one thing at a time. Ten looks in a loop are ten runs of the
model; ten looks in one `witt.compute([...])` are one. The same goes for prompts
(`m.prompts([...])`) and generations. witt warns when a line has run the model ten
times. The [manual](manual.md#14-from-a-line-to-a-run) shows how a line becomes a run.
