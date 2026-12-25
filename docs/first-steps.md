# First steps

You know a little Python: names, lists, `for`, calling a function. This page
needs no more. You will look inside a language model while it reads a sentence,
and change what it has in mind.

The grey block under an example is what it printed.

## 1. Start

In a terminal, once:

```bash
pip install git+https://github.com/TuxTu/Wittgenstein
```

Then, in Python (a notebook is best, or type `python`):

```python
import witt

m = witt.load("Qwen/Qwen3-0.6B")
```

`m` is the model. This one is small enough for a laptop. The first time, it is
downloaded (1.5 GB); after that it starts in seconds.

Give it a text, and let it go on:

```python
p = m.prompt("The capital of France is")
p.generate(5).text
```
```
' Paris. The capital of'
```

That is all a language model does: it goes on with a text. `generate(5)` asks for
five more pieces.

## 2. The model reads in pieces

```python
p.tokens
```
```
['The', ' capital', ' of', ' France', ' is']
```

The pieces are called **tokens**. Many are a whole word, with the space before it.
A rare word is cut into several:

```python
m.prompt("A hippopotamus!").tokens
```
```
['A', ' hipp', 'opot', 'amus', '!']
```

Tokens are counted as in any Python list: `p.tokens[0]` is the first, and
`p.tokens[-1]` the last.

## 3. What is inside

The model works in rounds, called **layers**. After every layer it has, for each
token, a long list of numbers. That list is what the model has "in mind" at that
token, at that moment. It is called a **hidden state**.

```python
h = p[3][12].resid_post
len(h)
```
```
1024
```

Read it from left to right: the text `p`, its token 3 (`' France'`), after layer 12.
`resid_post` is the place: what leaves the layer. You can always write
`resid_post`; the other places have names too, and can wait.

```
p [3] [12] .resid_post
   │    └──── which layer
   └───────── which token
```

Here are the first five of its numbers:

```python
h[:5]
```
```
tensor([ 3.3659,  5.2138,  0.6014, -0.8884, -0.3199])
```

Nobody can read these. So ask what the model would say next if it had to answer
with what it has in mind now:

```python
p[-1][27].resid_post.words(3)
```
```
[(' Paris', 0.6569), (' located', 0.0278), (' the', 0.0235)]
```

Layer 27 is the last one, so this is what it really is about to say: each word with
its chance (1 is certain, 0 is never).

## 4. Watch it make up its mind

The same question after an early layer, a later one, and so on:

```python
for layer in [0, 8, 16, 20, 24, 27]:
    print(layer, p[-1][layer].resid_post.words(3))
```
```
0 [(' only', 0.1806), (' often', 0.1103), (' indeed', 0.1)]
8 [(' a', 0.5277), (' has', 0.102), (',', 0.0539)]
16 [('____', 0.1989), (' a', 0.1722), (',', 0.1283)]
20 [('____', 0.5589), (' ______', 0.3075), (' __', 0.0442)]
24 [(' Paris', 0.955), ('____', 0.0081), (' city', 0.0064)]
27 [(' Paris', 0.6569), (' located', 0.0278), (' the', 0.0235)]
```

At first there is nothing sensible. The answer appears only in the last few layers.

## 5. Change its mind

Here is another text:

```python
q = m.prompt("The capital of Italy is")
q.tokens
```
```
['The', ' capital', ' of', ' Italy', ' is']
```

Now take what the model has in mind at `Italy`, and put it where it has `France`:

```python
x = p.clone()
x["France"][12].resid_post = q["Italy"][12].resid_post
x.generate(5).text
```
```
' Rome, and the capital'
```

You did not touch the text. It still says France:

```python
x.text
```
```
'The capital of France is'
```

But at that word, after layer 12, the model has Italy in mind, and it goes on from
there. That is an **edit**. An edit is an ordinary Python line: a place, `=`, and
what to put there. `+=`, `-=` and `*=` change what is there.

(`p.clone()` is a copy of `p`, so that `p` stays as it was. And you can name a token
by its number, `x[3]`, or by its word, `x["France"]`.)

## 6. Give it a mood

What is the difference between a happy and a sad sentence, inside the model? Take
one away from the other:

```python
happy = m.prompt("I feel wonderful and happy")
sad = m.prompt("I feel terrible and sad")
mood = happy[-1][14].resid_post - sad[-1][14].resid_post
```

`mood` is a list of numbers too, as long as a hidden state. Add it to every token of
another text (`[:]` means all of them), and let the model go on:

```python
s = m.prompt("I think that this movie is")
s.generate(12).text
```
```
" a good one. I think that it's a good movie"
```

```python
a = s.clone()
a[:][14].resid_post += mood
a.generate(12).text
```
```
" a great movie. I think that it's a great movie"
```

```python
b = s.clone()
b[:][14].resid_post -= mood
b.generate(12).text
```
```
" too long. I'm not sure if it's worth watching"
```

Plus the mood, minus the mood. This is called **steering**.

## 7. Many texts at once

```python
countries = ["Spain", "Japan", "Egypt"]
g = m.prompts([f"The capital of {c} is" for c in countries])
g.generate(3).texts
```
```
[' Madrid. The', ' Tokyo. The', ' Cairo. The']
```

Several texts together take about as long as one. So do not call `generate` in a
loop: make a list first.

## 8. When a line does not work

The last line of the message says what is wrong, and what to write instead:

```python
p["Germany"]
```
```
SiteError: 'Germany' is not in this text: 'The capital of France is'
```

```python
p[3].resid_post
```
```
SiteError: resid_post is a hidden state at a layer (0 to 27): name it before the module, p[3][layer].resid_post
```

```python
p[3][12].resid_post = "Italy"
```
```
TypeError: a hidden state is numbers, and 'Italy' is text. What can be used here is the hidden state of a text: m.prompt('Italy')[-1][12].resid_post
```

And when nothing goes wrong, but nothing changes either?

```python
h = p[3][12].resid_post
h = h * 2
```

This makes a new list of numbers and calls it `h`. The model keeps its own. To
change what the model has in mind, write `h *= 2`, or put the place itself on the
left of the `=`.

## 9. Now you

* In section 5, use another layer than 12, on both sides of the `=`. Which layers work? Try
  0, 20 and 27.
* Make the capital of France Tokyo.
* Add the mood twice: `+= 2 * mood`. Then five times. What becomes of the text?
* Make a mood of your own, from two texts that differ in one thing. Not every one
  works. Finding out which do, and at which layer, is what researchers do with this.
* Talk to it: `m.chat("Who are you? /no_think").generate(100, stop=True).text`

To see what you changed in a text, look at its `edits`:

```python
x.edits
```
```
(<edit 1: set p3[3][12].resid_post: ' France'>,)
```

## The words

| word | what it is |
|---|---|
| prompt | the text you give the model |
| token | a piece of that text, often a word |
| layer | one round of the model's work; this model has 28, counted 0 to 27 |
| hidden state | the numbers the model has for one token after one layer |
| edit | a change you make to hidden states |
| steering | adding the same numbers to many hidden states |

Next: [the manual](manual.md) has everything else, step by step, with examples that
run in the same way.
