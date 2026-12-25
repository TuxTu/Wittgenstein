# The Wittgenstein manual

witt reads, changes and differentiates the hidden states of a language model.
You name a hidden state by its token, its layer and its module, and use it like
a PyTorch tensor.

* [Part I](#part-i-using-it): how to use it, from the first line to training an
  intervention.
* [Part II](#part-ii-how-it-works): what happens inside, between a line of code
  and a run of the model, and what is kept where.
* [Appendix](#appendix-a-every-name): every name and option in one place, and
  the words used here.

You need to know PyTorch, and roughly what a transformer is. If you don't, begin
with [first steps](first-steps.md): a little Python is enough for it.

**The examples are one notebook.** They were run in order, each uses what the
ones before it made, and the block under an example is what it printed: with
`Qwen/Qwen3-0.6B`, on a CPU, in float32. (On a GPU the model runs in bfloat16,
and numbers differ from the third digit on.) `python scripts/manual.py` runs
them again and says where this page is out of date.

The [guide](guide.md) has the same interface as a compact reference, with every
exception to every rule.

| Part I: using it | Part II: how it works |
|---|---|
| 1. [Install and first run](#1-install-and-first-run) | 14. [From a line to a run](#14-from-a-line-to-a-run) |
| 2. [Naming a hidden state](#2-naming-a-hidden-state) | 15. [The sheet: what an edit reaches](#15-the-sheet-what-an-edit-reaches) |
| 3. [Reading](#3-reading) | 16. [The store: what is kept](#16-the-store-what-is-kept) |
| 4. [Editing](#4-editing) | 17. [How edits are applied](#17-how-edits-are-applied) |
| 5. [Generating](#5-generating) | 18. [The engines](#18-the-engines) |
| 6. [Conversations](#6-conversations) | 19. [Prompts made from prompts](#19-prompts-made-from-prompts) |
| 7. [Several prompts at once](#7-several-prompts-at-once) | 20. [Where it is in the code](#20-where-it-is-in-the-code) |
| 8. [Gradients and training](#8-gradients-and-training) | |
| 9. [Reading less than a whole vector](#9-reading-less-than-a-whole-vector) | **Appendix** |
| 10. [Ready-made experiments](#10-ready-made-experiments) | A. [Every name](#appendix-a-every-name) |
| 11. [The interactive session](#11-the-interactive-session) | B. [Words](#appendix-b-words) |
| 12. [Engines and options](#12-engines-and-options) | |
| 13. [When something goes wrong](#13-when-something-goes-wrong) | |

---

# Part I: using it

## 1. Install and first run

```bash
pip install git+https://github.com/TuxTu/Wittgenstein
```

This needs Python 3.10 or later. It runs on a CUDA GPU, an Apple GPU or a CPU,
the first of these there is. Two faster engines, SGLang and vLLM, are in
[chapter 12](#12-engines-and-options); the code you write is the same.

```python
import torch, witt

m = witt.load("Qwen/Qwen3-0.6B")
p = m.prompt("The Eiffel Tower is in the city of")
p.generate(8).text
```
```
' Paris, France. The Eiffel'
```

**Read** a hidden state: the last token's, as it leaves layer 20.

```python
h = p[-1][20].resid_post
h.shape, h.norm()
```
```
(torch.Size([1024]), tensor(163.5756))
```

**Change** some, and let the model go on from there. Here the four tokens of
"Eiffel Tower" get, at layer 12, the hidden states that "Colosseum" has in
another prompt:

```python
q = m.prompt("The Colosseum is in the city of")
x = p.clone()
x[1:5][12].resid_post = q[1:5][12].resid_post
x.generate(8).text
```
```
' Rome, and the city is in the'
```

The text still says Eiffel Tower; the model now answers Rome. That is the whole
interface: load a model, make a prompt, name hidden states, use PyTorch on
them, generate. The rest of this part is what you can do with it.

## 2. Naming a hidden state

A model cuts a text into tokens and passes each of them through its layers.
Between any two steps every token is a vector, its hidden state there.

```python
print(p.tokens)
len(p), m.n_layers, m.d_model
```
```
['The', ' E', 'iff', 'el', ' Tower', ' is', ' in', ' the', ' city', ' of']
(10, 28, 1024)
```

Ten tokens, 28 layers, vectors of 1,024 numbers. (The space before a word belongs
to its token.) To name a hidden state, say which token, which layer, and where
in the layer, in this order:

```
p [-1] [20] .resid_post
   │    │     └─ the module: where in the layer
   │    └─────── the layer, counted from 0
   └──────────── the token, counted from 0; negative: from the end
```

**The modules** are the places that have a name. The model as a whole:

```
 embed ──► layer 0 ──► layer 1 ──► … ──► layer 27 ──► final_norm ──► logits
```

One vector per token, the *residual stream*, runs through all of it. In each layer
attention and the MLP read it and add to it:

```
                attention                      MLP, or experts
              ┌──────────────┐                ┌───────────────┐
              │ attn_pattern │                │ router_logits │
              │ attn_z       │                │ mlp_act       │
              └──────────────┘                └───────────────┘
               ▲            │ attn_out         ▲             │ mlp_out
               │            ▼                  │             ▼
 resid_pre ────┴────────────+── resid_mid ─────┴─────────────+── resid_post
```

`resid_post` of a layer is `resid_pre` of the next.

| module | what it is | its shape, for one token |
|---|---|---|
| `embed` | what enters layer 0: the token's embedding | d |
| `resid_pre` | the stream entering the layer | d |
| `attn_pattern` | how much each head attends to each token | heads × tokens |
| `attn_z` | what each head puts out, before the heads are mixed | heads × head size |
| `attn_out` | what attention adds to the stream | d |
| `resid_mid` | the stream after attention | d |
| `router_logits` | how a mixture-of-experts layer rates its experts | experts |
| `mlp_act` | the neurons of the MLP (not in a mixture-of-experts layer) | neurons |
| `mlp_out` | what the MLP, or the experts, add to the stream | d |
| `resid_post` | the stream leaving the layer | d |
| `final_norm` | the stream after the final norm (last layer only) | d |
| `logits` | the score of every possible next token (last layer only) | vocabulary |

**Selecting.** One token or layer drops its axis; several keep it. Tokens and
layers may share one bracket. `p[-1].logits` needs no layer, since only the last
one has logits.

```python
for h in (p[3][5].resid_post,           # one token, one layer
          p[:, 5].resid_post,           # every token, layer 5
          p[[2, 7], 10:14].attn_out,    # tokens 2 and 7, layers 10 to 13
          p[3, 5].attn_z,               # 16 heads of 128 numbers
          p[3, 5].attn_z[7],            # head 7 of them
          p[:, 5].attn_pattern,         # for each token: 16 heads over 10 tokens
          p[-1].logits):                # one number for each token there is
    print(tuple(h.shape))
```
```
(1024,)
(10, 1024)
(2, 4, 1024)
(16, 128)
(128,)
(10, 16, 10)
(151936,)
```

**By its text.** Tokens can be named by the words they are. A token that is partly in
the words is taken whole:

```python
p["Eiffel Tower"][12].resid_post.shape, p.find("Eiffel Tower")
```
```
(torch.Size([4, 1024]), Span(Eiffel Tower 1:5))
```

Words that are in the text more than once are refused; `p.find(words, 0)` is the first
place, `p.find(words, -1)` the last, and `p[...]` takes what `find` gives.

An address holds no numbers. It says where to look, and as of which edit
(`@v0`: none yet):

```python
p[3][5]
```
```
ActivationRef(p0[3][5] @v0: 'el')
```

## 3. Reading

Once it has a module, an address is used as a tensor: every PyTorch function,
method and operator takes it. Shapes and types are known at once, and a mistake
in them is reported at the line that makes it.

**The model runs when you look at a number**: `print`, `float()`, `.item()`,
`.tolist()`, `.cpu()`, `.numpy()`, an `if`. Until then nothing has run.

```python
h = p[:, 20].resid_post         # nothing runs
h.norm(dim=-1)                  # shown, so it runs: one number a token
```
```
tensor([6583.9336,  170.2487,  177.5786,  172.9813,  181.3846,  185.5065,
         167.2313,  175.6188,  193.7960,  163.5756])
```

(The first token's state is huge, in most models. Leave it out of averages.)

Two prompts compared at their last token, layer by layer:

```python
torch.cosine_similarity(p[-1, :].resid_post, q[-1, :].resid_post, dim=-1)
```
```
tensor([0.9988, 0.9978, 0.9950, 0.9934, 0.9904, 0.9846, 0.9696, 0.9587, 0.9232,
        0.9241, 0.9278, 0.9476, 0.9465, 0.9391, 0.9386, 0.9367, 0.9454, 0.9470,
        0.9444, 0.9508, 0.8969, 0.8281, 0.8239, 0.8250, 0.8593, 0.8678, 0.8629,
        0.7625])
```

The most likely next tokens:

```python
p[-1].logits.words()
```
```
[(' Paris', 0.885), (' the', 0.0094), (' Chicago', 0.006), (' La', 0.0048), (' E', 0.0048)]
```

That is `softmax(-1).topk(5)`, with the tokens as text.

How well the model predicted each token of the prompt itself (the logarithm of
the probability it gave that token):

```python
for token, score in zip(p.tokens[1:], p.logprob().tolist()):
    print(f"{score:7.2f} {token!r}")
```
```
  -8.88 ' E'
  -1.43 'iff'
  -0.00 'el'
  -0.01 ' Tower'
  -1.09 ' is'
  -4.40 ' in'
  -1.40 ' the'
  -1.41 ' city'
  -0.14 ' of'
```

**Several values, one run.** Each look runs the model for what it needs. A loop
that looks at one value a turn therefore runs it once a turn (at the tenth, witt says
so). Collect the values first and look at them together:

```python
norms = [x[-1][20].resid_post.norm() for x in (p, q)]     # nothing runs
torch.stack(norms)                                        # one run for both prompts
```
```
tensor([163.5756, 164.2413])
```

`witt.compute(a, b, ...)` does the same for values of any kind and gives them
back as plain tensors:

```python
paris, rome = m.token(" Paris"), m.token(" Rome")         # mind the space before the word
witt.compute(p[-1].logits[paris], q[-1].logits[paris])
```
```
[tensor(18.4266), tensor(8.4700)]
```

**What you take out is yours.** `h.cpu()` is an ordinary tensor. Changing it
does not change the model.

**What you have read is kept.** Asking for it again does not run the model, and
asking for more runs it for what is missing only ([chapter
16](#16-the-store-what-is-kept)).

## 4. Editing

An in-place change of an activation is an edit of its prompt: from then on the
model runs with it. The rule is PyTorch's own. What would change the memory of
a tensor edits; what makes a new tensor does not.

| you write | what it does |
|---|---|
| `x[-1][20].resid_post += v` | adds a vector |
| `x[:, 8].mlp_out *= 0.5` | scales |
| `x[:, 8].mlp_out.zero_()` | switches it off |
| `x[2][8].attn_z[5] = 0` | switches off one attention head |
| `x[1:5][12].resid_post = q[1:5][12].resid_post` | puts in the states of another prompt |
| `x[:, 8].resid_post.clamp_(-10, 10)` | any in-place method of PyTorch |
| `y = x[-1][20].resid_post + v` | **no edit**: `y` is a new value |

**A prompt keeps its edits**, in the order you wrote them. They apply to
everything read or generated from it afterwards.

```python
x = p.clone()
x[:, 8].mlp_out.zero_()
x[-1][20].resid_post *= 1.5
x.edits
```
```
(<edit 1: scale p3[0:10][8].mlp_out: 'The Eiffel Tower is in the city of'>, <edit 2: scale p3[-1][20].resid_post: ' of'>)
```

**`clone()` makes a branch**: a new prompt with the same tokens and the edits so
far. Edit a clone, and the prompt it came from is still there as it was. A clone
costs next to nothing; make one for every variant you try.

**`=` sets numbers, `+=` and `*=` act while the model runs.** For one layer it makes
no difference. Over several layers it does. `h += v` adds `v` at each of them, and
each block passes on what was added below it, so the last layer has moved by more
than `v`. `h[...] = h + v` gives every layer the numbers it had, plus `v` once:

```python
v = 0.1 * p[-1][12].resid_post.cpu()
a, b = p.clone(), p.clone()
a[-1][10:16].resid_post += v
h = b[-1][10:16].resid_post
h[...] = h + v
was = p[-1][15].resid_post
v.norm(), (a[-1][15].resid_post - was).norm(), (b[-1][15].resid_post - was).norm()
```
```
(tensor(4.8969), tensor(28.4159), tensor(4.8969))
```

A line changes what it names and nothing else: `h[..., 5] = 0` holds one feature at
0, and the others stay what the model makes of them.

**A value you read before an edit stays as it was.** So before and after are two
tensors:

```python
before = x[-1][22].resid_post
x[-1][20].resid_post *= 1.5
float(before.norm()), float(x[-1][22].resid_post.norm())
```
```
(373.69073486328125, 490.9185791015625)
```

### Where does the answer come from?

With this much you can do *activation patching*: give a prompt some hidden states
of another one and see whether its answer follows. Six places in the text times
28 layers are 168 edited prompts; they run as one batch.

```python
def rome_over_paris(x):
    return x[-1].logits[rome] - x[-1].logits[paris]

places = {"Eiffel Tower": slice(1, 5), "is": 5, "in": 6, "the": 7, "city": 8, "of": 9}
scores = []
for where in places.values():
    for layer in range(m.n_layers):
        x = p.clone()
        x[where][layer].resid_post = q[where][layer].resid_post
        scores.append(rome_over_paris(x))
scores = torch.stack(scores).reshape(len(places), m.n_layers).cpu()

low, high = witt.compute(rome_over_paris(p), rome_over_paris(q))
share = (scores - low) / (high - low)           # 0: still Paris, 1: as much Rome as q

def picture(table, names):                      # blank: 0, full: 1
    print(" " * 13 + "".join(f"{layer:<5}" for layer in range(0, m.n_layers, 5)))
    for name, line in zip(names, table.clamp(0, 1).tolist()):
        print(f"{name:>12} " + "".join(" ░▒▓█"[round(4 * s)] for s in line))

picture(share, places)
```
```
             0    5    10   15   20   25
Eiffel Tower ████▓▓██████████████░░
          is
          in                      ░░
         the
        city
          of                     ▒▓▓▓▓▓██
```

Each line is a place in the text, each column a layer. Up to layer 19 the city is at
the monument's own tokens. From layer 21 on it is at the last token, where the answer
is given. Layers 20 and 21 move it from the one to the other.

### Edits witt adds

These have no PyTorch spelling. Their change is worked out from the hidden state
itself, inside the engine, so they work on tokens still to be generated too, as `=`,
`+=`, `*=` and `zero_()` do. Like PyTorch's in-place methods, their names end in an
underscore.

| edit | what it does |
|---|---|
| `x.project_out_(v)` | removes the direction `v` (or several) |
| `x.clamp_along_(v, min=a, max=b)` | keeps the part along `v` within bounds |
| `x.add_normed_(v)` | adds the direction `v` at the state's own length |
| `x.add_lowrank_(A, b, B)` | adds `(x·A + b)·B`: a small trainable intervention |
| `x.set_features_(sae, ids, value)` | sets features of a sparse autoencoder |
| `x.scale_features_(sae, ids, factor)` | scales them (0 switches them off) |
| `router_logits.route_(on=[3], off=[5])` | makes experts used, or not |
| `attn_pattern.block_(tokens)` | keeps tokens from attending to those tokens |

For example, no token after the monument may look at it, in any layer:

```python
x = p.clone()
x[5:, :].attn_pattern.block_([1, 2, 3, 4])
x.generate(8).text
```
```
' Minsk, and the city is in'
```

Without the monument it can only guess.

## 5. Generating

```python
g = p.generate(12)
print(g.text)
print(g.tokens)
```
```
 Paris, France. The Eiffel Tower is 3
[' Paris', ',', ' France', '.', ' The', ' E', 'iff', 'el', ' Tower', ' is', ' ', '3']
```

It runs when you look at it, once: `g` is one sample and stays that sample. The
options:

| option | meaning |
|---|---|
| `temperature=0.8` | samples; 0, the default, takes the most likely token |
| `top_p=0.9`, `top_k=50` | samples among the likeliest only |
| `seed=1` | the same seed gives the same sample from the same probabilities (SGLang must be started for this; its message says how) |
| `stop=True` | ends at the model's end-of-sequence token |
| `stop="</think>"` | ends at that token too; an id or a list works as well |

Without `stop` you get exactly the number of tokens you asked for (32 if you name
none); `g.text` still ends where the model ended its answer. With it you get at most
that many, and the token it stopped at is the last one.

**What was generated has hidden states too.** A generation is addressed like a
prompt, counting from its first token:

```python
g[:][20].resid_post.shape, g[0][20].resid_post.norm()
```
```
(torch.Size([11, 1024]), tensor(189.6943))
```

Eleven for twelve tokens: the last one was never fed back into the model, so it
has none. Reading them afterwards passes the tokens through the model once more; it
does not generate again. `witt.compute(g, g[:][20].resid_post)` gets the tokens and
their hidden states in one run.

```
 tokens       The … city  of   ┆  Paris   ,   France   .   …   last
 addressed    p[0] … p[8] p[9] ┆  g[0]   g[1]  g[2]   g[3]  …   –
 it predicts        of   Paris ┆   ,    France  .      …
```

The first generated token is predicted at the prompt's last token. Two names
stand for tokens that do not exist yet, so you can edit them beforehand:
`witt.GEN` is every token that will be generated, `witt.ALL` those and the
prompt's.

### Steering

A direction in the hidden states, from a few sentences that differ in one
respect: the mean over the first set minus the mean over the second.

```python
from witt.methods.directions import mean_difference

liked = ["I love this film, it is wonderful", "What a great day, I am so happy",
         "The food was delicious and lovely"]
hated = ["I hate this film, it is terrible", "What an awful day, I am so sad",
         "The food was disgusting and nasty"]
liking = mean_difference(m, liked, hated).unit(14)         # at layer 14, length 1
```

Added at every token while the model writes:

```python
review = m.prompt("I think that this movie is")
for strength in (-20, 0, 20):
    x = review.clone()
    x[witt.ALL][14].resid_post += strength * liking
    print(f"{strength:>4}{x.generate(12).text}")
```
```
 -20 bad. I think it's not funny. I don't
   0 a good one. I think that it's a good movie
  20 a great example of how the world can be created through the
```

### One token at a time

`p.step()` is a new prompt: `p` and the token the model says next. It has the
edits of `p`, and `p` stays as it is. So you can look at each token, or edit it,
before the next one comes.

```python
x = review.clone()
for _ in range(4):
    x = x.step()
    print(f"{float(x[-1][14].resid_post @ liking):6.2f} {x.tokens[-1]!r}")
```
```
 -3.59 ' a'
  3.33 ' good'
  1.27 ' one'
 -0.13 '.'
```

Each step runs the whole prompt. For many tokens use `generate`.

### Watching while it runs

`witt.monitor` reports hidden states while the model is generating, token by
token. Give each value a name; `when` chooses which tokens are reported: a
token, a word, or a test of your own.

```python
g = m.prompt("The hotel was beautiful, but the staff was").generate(8)
watch = witt.monitor(g, liking=g[:][14].resid_post @ liking)
for event in watch:
    print(f"{event.step} {float(event['liking']):6.2f} {event.piece}")
```
```
0  -7.67  not
1  -3.94  very
2  -3.88  helpful
3  -6.00 .
4  -2.95  The
5  -1.18  hotel
6  -0.28 's
```

```python
g = m.prompt("The hotel was beautiful, but the staff was").generate(30)
for event in witt.monitor(g, liking=g[:][14].resid_post @ liking,
                          when=lambda event: float(event["liking"]) < -5):
    print(event.step, event.piece)
```
```
0  not
3 .
```

If the generation may stop early, its tokens cannot be named beforehand: give a
function of it instead, `liking=lambda g: g[:][14].resid_post @ liking`.

### Feeding states back

With `latent=k` the first k steps feed the model its own last hidden state
instead of a token ("continuous thoughts"). Those k tokens are placeholders;
language goes on after them.

```python
g = p.generate(8, latent=3)
g[:3][0].embed.shape                       # the three states that were fed
```
```
torch.Size([3, 1024])
```

## 6. Conversations

`m.chat` puts messages through the model's own chat template. The tokens of each
message have a name: `c.user[0]`, `c.assistant[0]`, `c.system[0]`, and
`c.messages[i]` for all of them in order.

```python
c = m.chat([{"role": "user", "content":
             "Is Canberra the capital of Australia? Answer in one short sentence."}])
g = c.generate(700, stop=True)
print(g.text)
```
```
<think>
Okay, the user is asking if Canberra is the capital of Australia. I need to confirm this. Let me think. I remember that Canberra is the capital city, right? It's the main city in the Northern Territory. So the answer should be yes. But I should make sure there's no confusion with other capitals. Also, maybe mention that it's the largest city in the Northern Territory. That way, the answer is clear and concise.
</think>

Yes, Canberra is the capital of Australia.
```

(It is a small model, and not all of its reasoning is right.) The conversation goes on
in a new chat, which is the old one and a message more:

```python
c = c.add_assistant(g)
answer = c.assistant[0]
answer, answer.reasoning
```
```
(Span(assistant 115:124), Span(assistant reasoning 23:113))
```

The answer and the reasoning behind it are two spans of tokens. Each selects
tokens like any other index:

```python
c[answer.reasoning][20].resid_post.shape, c[answer[-1]][20].resid_post.shape
```
```
(torch.Size([90, 1024]), torch.Size([1024]))
```

**Edits stay on their tokens.** Here the answer is steered, and then a second
question is asked:

```python
c[answer][14].resid_post += 20 * liking
print(c.edits)
c = c.add_user("And what is the capital of Peru? Answer in one short sentence.")
print(c.edits)
print(c.assistant[0].reasoning)
```
```
(<edit 1: add p193[115:124][14].resid_post: 'Yes, Canberra is the capital of Austr...'>,)
(<edit 1: add p194[21:30][14].resid_post: 'Yes, Canberra is the capital of Austr...'>,)
None
```

The answer is now at token 21, and the edit moved with it: this model's template leaves
the reasoning of earlier answers out once a new question follows. A chat always has
exactly the tokens its template gives; an edit of tokens that are left out goes with
them.

```python
print(c.generate(400, stop=True).text)
```
```
<think>
Okay, the user just asked about the capital of Peru and wants a one-sentence answer. Let me recall. I know that Peru's capital is Lima. But wait, is there any chance it's another city? No, I think Lima is definitely the capital. Let me make sure. Oh right, Peru's capital is Lima. So the answer should be straightforward. Just state that Lima is the capital of Peru. That's all in one sentence. I don't see any trick here. The user probably just needs the answer without extra details.
</think>

Lima is the capital of Peru.
```

`c.add_user(text)`, `c.add_assistant(text or generation)`, `c.add_system(text)`
and `c.add(message)` all return a new chat and leave the old one as it is.

## 7. Several prompts at once

```python
b = m.prompts(["The capital of France is", "The capital of Italy is", "The capital of Spain is"])
b.generate(6).texts
```
```
[' Paris. The capital of Italy', ' Rome. The capital of France', ' Madrid. The capital of France']
```

`b[0]` is one of them, a prompt. `b[:]` addresses all of them: the first axis of
what you read is then the prompt.

```python
b[:][-1][20].resid_post.shape
```
```
torch.Size([3, 1024])
```

```python
b[:][-1].logits.argmax(-1), [m.tokenizer.decode([i]) for i in b[:][-1].logits.argmax(-1).tolist()]
```
```
(tensor([12095, 21718, 24081]), [' Paris', ' Rome', ' Madrid'])
```

An edit of `b[:]` is one edit in each; a value with a line for each prompt gives
each its own. What would have a different length in each prompt can be edited but
not read as one tensor: witt never pads.

```python
b[:][-1][24].resid_post = b[:][-1][24].resid_post.flip(0)       # first and last swap states
b.generate(6).texts
```
```
[' Madrid. The capital of Spain', ' Rome. The capital of France', ' Paris, and the capital of']
```

The prompts of `torch.stack` or `witt.compute` run together as well. Use whichever
reads better.

## 8. Gradients and training

Gradients are PyTorch's. What needs one runs on the PyTorch engine by itself,
whichever engine you loaded.

**How much does each hidden state matter?** The gradient of a score with respect
to every hidden state, in one forward and one backward pass:

```python
(grad,) = torch.autograd.grad(rome_over_paris(p), p[:, :].resid_post)
grad.shape
```
```
torch.Size([10, 28, 1024])
```

**Training an intervention.** A tensor that requires a gradient and is used in an
edit is a parameter: every run uses it as it is at that moment. So a training
loop is an ordinary PyTorch loop over one prompt.

```python
v = torch.zeros(m.d_model, requires_grad=True)
x = p.clone()
x[-1][14].resid_post += v

optimizer = torch.optim.Adam([v], lr=0.05)
for step in range(20):
    loss = -x[-1].logits.log_softmax(-1)[rome]
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 5 == 0:
        print(step, round(loss.item(), 2))
x.generate(8).text
```
```
0 7.89
5 4.62
10 1.51
15 0.04
' Rome, and the city is in the'
```

**From rewards.** Generate at full speed, score the texts, then score the same
tokens again with gradients: `g.logprob()` is the log-probability of each
generated token under the prompt's edits.

```python
w = torch.zeros(m.d_model, requires_grad=True)
b = m.prompts(["The film was", "The weather today is", "My dinner was", "This book is"])
b[:][witt.ALL][14].resid_post += w

g = b.generate(12, temperature=1.0)
reward = torch.tensor([float(len(text)) for text in g.texts])         # any score of the texts
loss = -((reward - reward.mean()) * g.logprob().sum(-1)).mean()
loss.backward()
w.grad.shape, bool(w.grad.abs().sum() > 0)
```
```
(torch.Size([1024]), True)
```

`x.add_lowrank_(A, b, B)` trains in the same way and depends on the state it
changes. `with torch.no_grad():` keeps everything off the graph.

## 9. Reading less than a whole vector

Reading a hidden state moves all its numbers to your program. If your code needs
less, write it as you would in PyTorch: these forms are recognized, computed where
the state is, and only the result is moved.

| you write | what is moved |
|---|---|
| `x @ v`, `x @ B.T`, `F.linear(x, B)` | the part along one direction, or several |
| `logits[..., [paris, rome]]` | the scores of these tokens |
| `logits.log_softmax(-1)[..., ids]` | their log-probabilities (`softmax`: probabilities) |
| `logits.topk(5)`, `.argmax(-1)`, `.max(-1)` | the largest and where they are |
| `sae.encode(x)[..., ids]` | features of a sparse autoencoder |
| `x.lens()` with any of the above | what a middle layer would answer |

The last one is the *logit lens*: it reads a hidden state of any layer as if it
were the last one's. `words()` shows it as text:

```python
said = p[-1, :].resid_post.words(2)             # a list for each layer
for layer in (0, 8, 16, 19, 20, 21, 24, 27):
    print(layer, said[layer])
```
```
0 [(' construction', 0.0474), (' change', 0.0473)]
8 [("'s", 0.4702), (',', 0.176)]
16 [('.', 0.5061), (' ', 0.1169)]
19 [(' ', 0.2422), (',', 0.1758)]
20 [(' ', 0.4406), (' "', 0.0799)]
21 [(' Paris', 0.366), (' ', 0.1149)]
24 [(' Paris', 0.722), (' city', 0.1473)]
27 [(' Paris', 0.885), (' the', 0.0094)]
```

```python
chance = p[-1, 18:].resid_post.lens().softmax(-1)[..., paris]
[round(c, 3) for c in chance.tolist()]
```
```
[0.0, 0.0, 0.016, 0.366, 0.026, 0.765, 0.722, 0.929, 0.945, 0.885]
```

## 10. Ready-made experiments

`witt.methods` has the common experiments, each written with the interface above,
so its source is also an example of it. The patching of chapter 4, for every
single token, is one line:

```python
from witt.methods.patching import activation_patching

result = activation_patching(m, q, p, rome_over_paris)       # from q, into p, scored
picture(result.normalized, p.tokens)
```
```
             0    5    10   15   20   25
         The
           E ░
         iff ░░░░░░░░░░░░░░░░░░░░
          el ░░░░░
       Tower ░░░░░░░░░░░░░░░░░░░░░
          is
          in                      ░░
         the
        city
          of                     ▒▓▓▓▓▓██
```

One token alone carries little of the monument; four together carried all of it.

| in `witt.methods` | what it does |
|---|---|
| `patching.activation_patching` | replaces every hidden state, one at a time, and measures the effect |
| `patching.attribution_patching` | estimates all of these at once from one gradient: quick, and rough |
| `patching.path_patching` | the effect of one component through another |
| `directions.mean_difference`, `ablate_direction`, `select_direction` | directions from contrasting texts; removing one; choosing the layer |
| `steering.fit_steering`, `reinforce_steering` | a steering vector from wanted answers, or from rewards |
| `probes.fit_probe`, `token_rows`, `auroc` | linear probes |
| `verbalize.patchscope`, `inject` | let a model describe a hidden state |
| `reasoning.trace`, `resample`, `suppression`, `receiver_heads` | which sentences of a chain of thought matter |
| `diffing.activation_difference`, `lens` | what a finetune changed |
| `collect.collect` | hidden states of a whole dataset, written to disk |

`help(activation_patching)` explains one; [research-recipes.md](research-recipes.md)
says which paper each follows.

## 11. The interactive session

```bash
python -m witt Qwen/Qwen3-0.6B
```

This opens a session in the terminal. ESC goes from one mode to the next:

| mode | you type | what happens |
|---|---|---|
| COMMAND `>>>` | Python | it runs; `m`, `prompts`, `torch` and `witt` are there |
| INSTRUCT `>` | a text | it is stored in `prompts` and shown token by token |
| CHAT `chat>` | a message | the model answers; the conversation is one entry of `prompts` |

<!-- session -->
```
> The capital of Australia is
The capital of Australia is
·  ·       ·  ·         ·
>>> p = prompts[0]
>>> p[-1][20].resid_post.norm()
tensor(171.9731)
>>> p[-1][20].resid_post *= 0
>>> generate(p, 8)
'The capital of Australia is \\boxed{1}.\n\nThe capital'
chat> What is the capital of Australia? /no_think
<think>

</think>

The capital of Australia is **Canberra**.
chat> And of Peru? /no_think
<think>

</think>

The capital of Peru is ** Lima**.
>>> c = prompts[-1]
>>> c[c.assistant[0]][20].resid_post.shape
torch.Size([10, 1024])
```

A `·` marks where each token begins. (`/no_think` is this model's own switch: it
answers without reasoning first.)

Tab completes names, Up and Down go through what you typed before, Ctrl+C stops
what is running, and `help` lists the rest. Start with `--chat` for CHAT mode,
`--vim` for vim keys, `--tui` for an interface with an input box (it needs
Node.js), `--engine sglang` for another engine. [cli.md](cli.md) has everything
about it.

## 12. Engines and options

```python
m
```
```
Model('Qwen/Qwen3-0.6B', 28 layers, d=1024, engine=TorchBackend)
```

| `engine=` | what runs the model | use it for |
|---|---|---|
| `"torch"` (default) | the transformers model, in this process | small runs, a CPU or a Mac, gradients |
| `"sglang"`, `"vllm"` | a serving engine, on a CUDA GPU | many prompts, long generations, large models |

The code is the same on each, and so are the results, up to rounding. With a
serving engine loaded, gradients and attention patterns still run on the PyTorch
engine, which is opened when it is first needed. A serving engine is installed
separately: put witt into the environment that has it (tested: SGLang 0.5.22,
vLLM 0.32.0). The [README](../README.md#setup-on-berzelius) shows it for
Berzelius.

<!-- not run -->
```python
import witt

if __name__ == "__main__":
    m = witt.load("Qwen/Qwen3-8B", engine="sglang")
    # or: witt.load("Qwen/Qwen3-8B", engine="vllm", engine_args={"tensor_parallel_size": 2})
```

In a script, everything belongs under `if __name__ == "__main__":`, as here. A serving
engine starts processes of its own, and each of them imports your file. (A notebook and
the interactive session need nothing.)

| option of `witt.load` | what it does |
|---|---|
| `device` | `"cuda"`, `"mps"` (an Apple GPU), `"cpu"`, or `"auto"`: spread over all CUDA GPUs |
| `dtype` | the precision, as in `"float32"`. Default: float32 on a CPU, bfloat16 on a GPU. SGLang has no float32 |
| `engine_args` | options of the serving engine, by its own names |
| `cache_bytes` | how much memory kept hidden states may take (4 GB) |
| `grad_checkpoint` | saves memory in the backward pass by computing layers twice; by itself when memory is short |
| `grad_device`, `grad_dtype` | for the PyTorch engine beside a serving engine |
| `release_during_grad` | the serving engine lends its GPU memory to the gradients, e.g. `("kv_cache",)` |
| `graph_sites` | not needed any more, and ignored: edits and reads get into a serving engine's compiled graphs by themselves |
| `tokenizer` | use this one instead of the model's |
| `trust_remote_code` | run Python code that comes with the model. Off by default; only for a model you trust |

**Models.** Any of these kinds: Llama, Mistral, Qwen 2 and 3, Gemma 1 to 3, GPT-2,
OLMo 2, GPT-OSS, DeepSeek V2, Mixtral, Qwen's mixtures of experts, Qwen3-Next; and
others that are built like Llama. Where a model lacks a module, the message says so.

**Precision.** In bfloat16 a number depends slightly on what runs in the same
batch. Compare a variant with a baseline computed in the same `witt.compute`. In
a mixture-of-experts model two experts can be rated almost equally; rounding then
decides which one is used, and two runs of the same tokens can differ by much
more.

**Not possible yet:** speculative decoding, pipeline or data parallelism, and an
engine on another machine. The support for Apple GPUs has not been run on a real
one, and the interactive session not on Windows.

## 13. When something goes wrong

witt reports a mistake at the line that makes it, if it can be known there.
Errors about a place, an edit or an engine are kinds of `witt.WittError`; using
something the wrong way is Python's own `TypeError` or `ValueError`.

**The place does not exist.** The message says why, or what there is.

```python
p[3][40].resid_post
```
```
SiteError: layer 40 out of range: this model has 28 layers, 0 to 27
```

```python
p[3][5].router_logits
```
```
SiteError: router_logits[5] does not exist: layer 5 has a dense MLP
```

**The module is missing.** Without one there are no numbers to use.

```python
p[3][5] + 1
```
```
TypeError: ActivationRef(p0[3][5] @v0: 'el') names no module yet, so it has no value: p[3][5].resid_post has one
```

**The shape does not fit.** The same check that PyTorch makes, before anything
runs.

```python
x = p.clone()
x[3][5].resid_post += torch.zeros(7)
```
```
EditError: add_ on p488[3][5].resid_post @v0: Attempting to broadcast a dimension of length 7 at -1! Mismatching argument at index 1 had torch.Size([7]); but expected shape should be broadcastable to [1024]
```

**It does not exist yet.** Tokens that will be generated can be edited, not read.
Read them from the generation.

```python
p[witt.GEN][20].resid_post.norm()
```
```
CompileError: p0[10:][20].resid_post @v0 names tokens past the prompt's: a generation of the prompt will produce them. Edit them here, and read them in the generation: g = p.generate(n); g[:][layer].resid_post
```

**A generation is a sample.** Edit the prompt, then generate again.

```python
g = p.generate(8)
g[:][20].resid_post += 1
```
```
TypeError: a generation is a sample, not editable: edit its prompt (e.g. prompt[witt.GEN]) before generating
```

**A word is several tokens.** `m.token` takes exactly one; mind the space.

```python
m.token("Colosseum")
```
```
ValueError: 'Colosseum' is 4 tokens, not one: ['Col', 'os', 'se', 'um']
```

**The lengths differ.** Read the prompts one by one, or a token each of them has.

```python
b = m.prompts(["The capital of France is", "The capital of the Netherlands is"])
b[:][:][20].resid_post.norm(dim=-1)
```
```
ValueError: the members' selections differ in shape [(5, 1024), (6, 1024)]: a ragged token selection cannot be stacked (no padding by design)
```

**No gradient.** A value read before the last edit belongs to the prompt as it was
then. Read it again after the edit.

```python
x = p.clone()
early = x[-1][20].resid_post
x[-1][10].resid_post *= 2
torch.autograd.grad(rome_over_paris(x), early)
```
```
ValueError: the output does not depend on p491[-1][20].resid_post @v0: it reads p491@v1. An activation keeps the version it was read at; read it again after the last edit
```

| what you see | likely reason |
|---|---|
| a loop is slow, and a warning says that a line has run the model ten times | it looks at one value a turn: collect them, then `torch.stack` or `witt.compute` |
| the same text runs again | every `m.prompt(...)` is a prompt of its own: keep one and `clone()` it |
| steering misses the first new token | that one is predicted at the prompt's last token: edit `witt.ALL`, not `witt.GEN` |
| `clamp_ needs the activation's own value` | the edit is on tokens to come: only the edits of [this list](#edits-witt-adds), `=`, `+=`, `*=` and `zero_()` work there |
| `An attempt has been made to start a new process before …` | a script with a serving engine: put its code under `if __name__ == "__main__":` ([chapter 12](#12-engines-and-options)) |
| a tensor function refuses an activation | it checks for `torch.Tensor`: give it `h.cpu()` |
| memory grows | hidden states are kept up to `cache_bytes`: load with less, or drop prompts you no longer need |

---

# Part II: how it works

## 14. From a line to a run

Two new prompts, one edit, and one look:

```python
tower = m.prompt("The Eiffel Tower is in the city of")
arena = m.prompt("The Colosseum is in the city of")
tower[1:5][12].resid_post = arena[1:5][12].resid_post
tower[-1].logits[rome]
```
```
tensor(20.5796)
```

What happened when the last line was shown:

```
 tower[-1].logits[rome]    an address, and "take one number of it": nothing has run
          │
          ▼
 the sheet of tower        which edit reached this hidden state last?  the first one
          │
          ▼
 the store                 is the number kept, as of that edit?  no
          │
          ▼
 the plan                  what must run, and in which order?  first arena, for the
          │                edit's value, then tower
          ▼
 the engine                one batched call for each stage: 4 vectors, then 1 number
          │
          ▼
 the store                 keeps what came back; now it can be shown
```

The plan of the last run can be read:

```python
print(m.last.plan.describe())
```
```
stage 0:
  p493@v0  patches=0  new_tokens=0  captures=[resid_post.12]  deps=[-]
stage 1:
  p492@v1  patches=1  new_tokens=0  captures=[logits.27~gather]  deps=[p493@v0]
```

`@v0` is a prompt before any edit, `@v1` after its first. `captures` is what is
read from the run: a module and its layer, and after `~` how it is cut down before
it leaves the engine. `deps` are the runs it needs first.

Every prompt of a stage is in the same call. So a sweep over variants is one call,
however many there are:

```python
variants = []
for layer in range(m.n_layers):
    x = tower.clone()
    x[-1][layer].mlp_out.zero_()
    variants.append(x[-1].logits[rome])
torch.stack(variants).cpu()
[len(stage) for stage in m.last.plan.stages]
```
```
[1, 28]
```

Two things follow. What you write is cheap: an address or an operation is a note,
made in about ten microseconds. And what a run costs depends on what you look at
together, not on how many lines you wrote.

## 15. The sheet: what an edit reaches

A prompt's hidden states are one table: tokens × layers × modules. The *sheet* of a
prompt is that table without the numbers. It holds the prompt's edits, each written
down once for its whole region, in the order you made them. There is one sheet for
a prompt, whatever is done to it.

**The rectangular rule.** In a language model a token depends only on the tokens
before it, and a layer only on the layers below. So an edit at token T, layer L can
change hidden states at tokens ≥ T and layers ≥ L, and no others: a rectangle with
the edit at its corner.

```
        token 0   1   2   3   4   5
 layer 5      ·   ·   ■   ■   ■   ■
 layer 4      ·   ·   ■   ■   ■   ■
 layer 3      ·   ·   E   ■   ■   ■     E  an edit at token 2, layer 3
 layer 2      ·   ·   ·   ·   ·   ·     ■  what it can change
 layer 1      ·   ·   ·   ·   ·   ·     ·  what it cannot: still valid
 layer 0      ·   ·   ·   ·   ·   ·
```

**Time.** The edits of a prompt are numbered in the order they were written: 1, 2,
3, … Which version of a hidden state is the current one? That of the last edit that
reaches it, or 0 if none does. With a second edit at token 4, layer 1:

```
        token 0   1   2   3   4   5
 layer 5      0   0   1   1   2   2
 layer 4      0   0   1   1   2   2
 layer 3      0   0   1   1   2   2     edit 1: token 2, layer 3
 layer 2      0   0   0   0   2   2     edit 2: token 4, layer 1
 layer 1      0   0   0   0   2   2
 layer 0      0   0   0   0   0   0
```

So all that has to be recorded of an edit's reach is one line: its corner and its
time. Nothing is written at the hidden states it reaches. When one is asked for,
its time is worked out from the corners.

An edit never erases an older version. A value you read before the edit asks for
its hidden state as of then, and gets it.

## 16. The store: what is kept

Every hidden state that is kept is in one place, the *store*. Addresses hold no
numbers. The store is a container and knows nothing of prompts or edits: it is given
an index and says whether there is a vector, takes one, or hands one out. The index
has this order:

| part of the index | what it is |
|---|---|
| whose | a number: each prompt has its own, and so has what a generation produced |
| layer and module | and which part, if only a part is kept (two logits at each of a thousand tokens) |
| token | the position |
| time | the edit that reached it last; 0: none |

First the position, then the edit. One token can have several vectors, one for each
time. Each is right for its time and stays so: nothing in the store ever becomes
wrong.

You can watch it. This looks at the inside, so these names may change:

```python
from witt.sheet import sheet_of

def kept(prompt):
    "The (token, time) of every vector the store has of a prompt."
    number = sheet_of(prompt._ir_prompt).number
    for place, table in m.executor.store._tables[number].items():
        print(f"layer {place.layer} {place.module}: {table.lines()}")

s = m.prompt("The Eiffel Tower is in")
s[:3][10].resid_post.cpu()
kept(s)
```
```
layer 10 resid_post: [(0, 0), (1, 0), (2, 0)]
```

**A read keeps exactly what it refers to**: three tokens were named, three vectors
are there.

```python
s[1:5][10].resid_post.cpu()
kept(s)
```
```
layer 10 resid_post: [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
```

**It computes only what is blank.** Of tokens 1 to 4 two were there; the model was
asked for 3 and 4.

```python
s[2][6].resid_post *= 2           # edit 1: token 2, layer 6
s[:5][10].resid_post.cpu()
kept(s)
```
```
layer 10 resid_post: [(0, 0), (1, 0), (2, 1), (2, 0), (3, 1), (3, 0), (4, 1), (4, 0)]
```

**An edit blanks only what it reaches.** Tokens 0 and 1 are still at time 0. Tokens
2 to 4 were computed again and are kept for time 1, next to their older versions,
the newest first.

```python
s[4][10].resid_post *= 2          # edit 2: token 4, layer 10
s[:5][10].resid_post.cpu()
kept(s)
```
```
layer 10 resid_post: [(0, 0), (1, 0), (2, 1), (2, 0), (3, 1), (3, 0), (4, 2), (4, 1), (4, 0)]
```

**A clone copies the index, not the vectors.** Both then point at the same ones.
What either computes or edits later is its own:

```python
x = s.clone()
x[1][8].resid_post *= 2           # edit 3, of the clone alone
x[:2][10].resid_post.cpu()
kept(x)
```
```
layer 10 resid_post: [(0, 0), (1, 3), (1, 0), (2, 1), (2, 0), (3, 1), (3, 0), (4, 2), (4, 1), (4, 0)]
```

More rules of the same kind:

* **A run is no longer or deeper than it must be.** The rectangular rule read
  backwards: a hidden state depends on no later token and no higher layer, so the
  model stops at the last token and the deepest layer you asked for. (All tokens run
  for an attention pattern, for gradients, and while a generation is watched. A
  serving engine runs all layers when something in the batch generates, or when the
  model is spread over several GPUs.)
* **A generation shares its prompt's vectors.** What it produced has a number of its
  own; at the prompt's tokens it uses the prompt's index, so these are computed once.
* **Part of a vector is taken from the whole** if the whole is kept. A small read of a
  part (one number, a norm, the five likeliest tokens) brings the whole vector, so the
  next look at that vector needs no run. A large one, over 1 MB of vectors, is kept as
  the part that was read.
* **What an edit decides needs no run**: reading back what you assigned.
* **It has a limit**, `cache_bytes`, 4 GB if you do not say. Over it, the vectors
  not used for longest go first, and are computed again if asked for. When a prompt
  is gone, so are its vectors, except those a clone still points at.
* **Not kept**: whatever carries a gradient or depends on a value you are training.
  It is different every time.

Every `m.prompt(...)` is a prompt of its own, also for the same text. To use what one
has already computed, clone it.

## 17. How edits are applied

A prompt keeps its edits as you wrote them. When it runs, they are first turned into
fewer steps that do the same:

| you wrote, on the same tokens | what runs |
|---|---|
| `x[...] = a`, later `x[...] = b` | the second only |
| `x += v`, a thousand times | one addition |
| `x *= 2` and `x += v`, in turns, any number of times | one multiplication and one addition |
| fifty assignments, a token each | one assignment of fifty vectors |
| `x += v`, `x.project_out_(u)`, `x += w` | three steps in this order: only `=`, `+=` and `*=` combine |

This is worked out for each run from the edits that run has. The list itself, `p.edits`,
is never changed, so a value read between two edits still shows the state between them.

Most edits run inside the engine, where the hidden state is, and cost next to
nothing: assignment, `+=`, `*=`, `zero_()`, of a whole vector or of some of its
features, and the edits witt adds. A line made from the numbers that are there
(`x.clamp_(...)`, `x[x > 0] = 0`, `x[...] = 0.5 * x + v`) reads them first, which is
one more run.

## 18. The engines

An engine gets, for each prompt, a list of edits and a list of reads, with exact
tokens and layers. It runs the model, makes the edits at the right moment, and
hands back what was read. How that is done differs:

| | SGLang, vLLM | PyTorch |
|---|---|---|
| where the model runs | in the engine's own processes | in yours |
| how witt gets in | through the engine's own way for extensions: a plugin (SGLang), a worker extension (vLLM). Their source is not changed | hooks on the transformers model |
| an edit | changes the engine's tensor in place | makes a new tensor, since gradients need the old one |
| many prompts | the engine's own scheduling, batched with other requests | batches of similar length |
| what comes back | one copy from the GPU for each step, through shared memory | the tensors themselves, on the gradient graph if needed |
| gradients, attention patterns | no | yes |

A prompt goes to the PyTorch engine if it needs a gradient or an attention pattern,
and to the engine you loaded otherwise. That is decided for each prompt, in one plan.

A request without edits or reads is an ordinary request to a serving engine, at its
full speed, and so is each step of a generation in which there is nothing to edit or
read. A serving engine is fast because it records its steps once and then launches them
whole (*CUDA graphs*). A step with something to do cannot use those. When the same kind
of step comes again and again, witt has the engine record one that holds the edits'
arithmetic and the reads; the values are put in before each step.

A request with edits never shares the engine's cache of attention states with another,
so an edited run cannot leak into a clean one.

Every engine is tested against the plain transformers model in float32, on 12
families of models: [sglang-integration.md](sglang-integration.md),
[vllm-integration.md](vllm-integration.md).

## 19. Prompts made from prompts

The tokens of a prompt never change. `clone()`, `step()` and `add_user(...)` each make
a new prompt, and hand two things on:

* **the edits**, each on the tokens it was made on, wherever they are now;
* **what is kept**, for the tokens that both prompts begin with. By the rectangular
  rule nothing that comes after a token changes it.

In the conversation of chapter 6:

```
 before   user: Is Canberra …  assistant: <think> … </think> Yes, Canberra …
                                          tokens 23 to 112   tokens 115 to 123 ◄ edit

 after    user: Is Canberra …  assistant: Yes, Canberra …  user: And what …
                                          tokens 21 to 29 ◄ edit
          └─── the same tokens ─────────┘
          what was computed of these is taken over
```

An edit of `witt.ALL` covers the new tokens as well. One of `witt.GEN` covers what the
model generates, before and after, but not a message you write.

## 20. Where it is in the code

| part | file | chapter |
|---|---|---|
| loading a model on an engine | `witt/loading.py`, `witt/backends/__init__.py` | 12 |
| prompts, generations, chats, groups | `witt/frontend/roots.py`, `chat.py`, `group.py` | 5–7 |
| addresses, and activations as tensors | `witt/frontend/address.py`, `ref.py` | 2–4 |
| what a line that changes one records | `witt/frontend/inplace.py` | 4 |
| the forms that move less | `witt/frontend/pushdown.py` | 9 |
| the modules of each kind of model | `witt/core/sites.py`, `arch.py` | 2 |
| the sheet | `witt/sheet.py` | 15 |
| the store | `witt/store.py` | 16 |
| the plan | `witt/compile.py` | 14 |
| combining edits | `witt/resolve.py`; what each edit does: `witt/edits.py` | 17 |
| running a plan | `witt/execute.py` | 14 |
| what an engine is given | `witt/wire.py` | 18 |
| the engines | `witt/backends/torch`, `sglang`, `vllm`; shared: `serving` | 18 |
| handing edits on | `witt/frontend/carry.py` | 19 |
| the interactive session | `witt/cli` | 11 |

To change or extend it: [framework-design.md](framework-design.md) has the design and
a recipe for each kind of addition (an edit, a module, a model family, an engine), and
[the course](../tutorial/README.md) walks through the code in fourteen assignments.

---

# Appendix A: every name

**Making things**

| name | what it gives |
|---|---|
| `witt.load(path, engine=..., ...)` | a model ([options](#12-engines-and-options)) |
| `m.prompt(text or ids)` | a prompt; `add_special_tokens=False` leaves out the start token some models want |
| `m.prompts([...])` | several prompts as one |
| `m.chat(messages)` | a chat; further options go to the model's chat template |
| `with m:` | below it, `witt.prompt`, `witt.prompts`, `witt.chat` and `witt.token` use this model, and `witt.current()` is it |

**A model** `m`: `n_layers`, `d_model`, `vocab_size`, `token(text)`, `tokenizer`,
`eos_ids` (where a generation may end), `spec` (`m.spec.layers_with("router_logits")`),
`compute(...)`, `last` (the plan of the last run).

**A prompt** `p`

| name | what it is |
|---|---|
| `p.text`, `p.tokens`, `p.token_ids`, `len(p)` | what it says |
| `p.find(words, occurrence)` | the tokens that these words are; `p["words"]` in an address |
| `p.edits`, `p.version` | its edits, and how many |
| `p[tokens][layers].module` | an activation |
| `p.clone()` | a branch |
| `p.generate(n, temperature, top_p, top_k, seed, stop, latent, latent_from)` | a generation |
| `p.step(n)` | a prompt with the next token, or the next n |
| `p.logprob()` | how likely each of its tokens was |

**A chat** `c` is a prompt, and has `c.messages`, `c.user`, `c.assistant`, `c.system`,
`c.role(name)`: spans of tokens, with `span[i]`, `span[a:b]`, `span.start`, `span.stop`
and `span.reasoning`; and `c.add_user`, `c.add_assistant`, `c.add_system`, `c.add`.

**A generation** `g`: `g.text`, `g.tokens`, `g.token_ids`, `g.edits`, `g.logprob()`,
`g[tokens][layers].module`. Of several prompts: `g.texts`, `g.token_ids`, `g[i]`.

**An activation** `h`: all of PyTorch, and

| name | what it does |
|---|---|
| `h.edits` | the edits that wrote it |
| `h.project_out_`, `clamp_along_`, `add_normed_`, `add_lowrank_`, `set_features_`, `scale_features_`, `route_`, `block_` | [edits witt adds](#edits-witt-adds) |
| `h.words(k)` | the k likeliest next tokens, as text with their probabilities: of logits, or of a layer's residual stream |
| `h.lens()` | what it would answer as the last layer; `h.lens((A, b))` corrects it first (a tuned lens) |
| `logits.next_logprob()` | the log-probability of the token that follows each |

**The rest**

| name | what it is |
|---|---|
| `witt.compute(...)` | values as plain tensors, in one run |
| `witt.GEN`, `witt.ALL` | the tokens to be generated; those and the prompt's |
| `witt.monitor(g, when=..., name=value)` | a `Monitor`: loop over it, or `.run(callback)`; afterwards `.values["name"]` |
| an `Event` | `step`, `token`, `piece`, `token_ids`, `event["name"]`, `values`, `previous`, `position`, `member` (of several prompts), `time` |
| `witt.SAE.load(path)` | a sparse autoencoder; `sae.encode(h)[..., ids]` |
| `witt.MODULES` | the names of all modules |
| `witt.Prompt`, `Chat`, `Generation`, `Span`, `Model`, `ActivationRef` | the types, for `isinstance` |
| `witt.WittError` | all of: `SiteError` (no such place), `EditError` (does not fit), `CompileError` (cannot be done as written), `WireError`, `BackendError` (the engine) |

# Appendix B: words

| word | here it means |
|---|---|
| token | a piece of text the model reads, and its position in the prompt |
| layer | one of the model's repeated steps, counted from 0 |
| module | a named place inside a layer: `resid_post`, `mlp_out`, … |
| hidden state | the vector at one token, layer and module |
| activation | what an address with a module names: one hidden state or many, used as a tensor |
| residual stream | the vector that runs through all layers, and that each layer adds to |
| to look at a value | to need its numbers: print it, `float()` it, `.cpu()` it |
| a run | the model computing a prompt once |
| edit | an in-place change of an activation, kept by its prompt |
| time, version | how many edits: a hidden state's time is the number of the last edit that reaches it |
| sheet | a prompt's table of hidden states, with its edits and without numbers |
| store | where the numbers are |
| blank | not in the store |
| plan, stage | what has to run for what you look at; the prompts that run together |
| engine | what runs the model: PyTorch, SGLang or vLLM |
