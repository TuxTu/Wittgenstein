"""What a beginner meets first: tokens as words, words as tokens, what a hidden
state says next, and what a slip is told (witt/frontend/words.py and the messages
of the front end). On the shared fp32 torch backend."""
import code
import sys
import warnings

import pytest
import torch

import witt
from conftest import fp32_close
from witt.errors import CompileError, SiteError
from witt.frontend.model import LOOKS
from witt.frontend.words import find, spell

TEXT = "The cat saw this. It is a cat."


@pytest.fixture()
def p(fm):
    return fm.prompt(TEXT)


def said(root, span) -> str:
    return "".join(root.tokens[span.start:span.stop])


# -- tokens as text ----------------------------------------------------------------------------

@pytest.mark.parametrize("text", [TEXT, "naïve café 🙂 日本語 𝛼β 𓀀𓀁", "  two  spaces\n\tand a tab ", "x", "𓀀"])
def test_the_tokens_are_the_text(fm, text):
    """Each token as the text it contributes, spaces where they are, no vocabulary
    marks; a character split over tokens is with the last of them."""
    q = fm.prompt(text)
    assert len(q.tokens) == len(q) and "".join(t.rstrip("�") for t in q.tokens) == text
    assert not any("Ġ" in t or "▁" in t for t in q.tokens)
    said_ = spell(fm.tokenizer, q.token_ids)
    assert said_.text == text and len(said_.places) == len(q)
    covered = [set(range(a, b)) for a, b in said_.places]
    assert set().union(*covered) == set(range(len(text)))
    for i, t in enumerate(q.tokens):                                      # each where its piece stands
        a, b = said_.places[i]
        assert text[a:b] == t if not t.endswith("�") else text[a:b].startswith(t[:-1]) and b - a == len(t)


def test_a_mark_for_no_character_is_a_character_too(fm):
    """``�`` can stand in the text itself (of two in a row, the pieces show one)."""
    q = fm.prompt("odd � mark")
    assert "".join(q.tokens) == "odd � mark"
    assert spell(fm.tokenizer, fm.prompt("odd �� mark��s").token_ids).text == "odd �� mark��s"


def test_a_character_over_several_tokens_is_all_of_them(fm):
    q = fm.prompt("I like 𓀀 a lot")
    s = q.find("𓀀")
    assert len(s) > 1 and said(q, s).replace("�", "").strip() == "𓀀"


def test_a_generations_tokens_are_text_too(p):
    g = p.generate(6)
    assert len(g.tokens) == 6 and g.tokens == spell(p._model.tokenizer, g.token_ids).pieces


# -- words as tokens ---------------------------------------------------------------------------

def test_words_name_their_tokens(p):
    s = p.find("saw this")
    assert said(p, s) == " saw this" and len(s) == s.stop - s.start
    h, by_words = p[s.start:s.stop][1].resid_post, p["saw this"][1].resid_post
    assert by_words.shape == h.shape and by_words.dim() == 2 and torch.equal(by_words, h)
    assert p["saw"][1].resid_post.shape == (1, p._model.d_model)          # a run of one keeps the axis
    assert said(p, p.find(" saw this ")) == " saw this"                   # the spaces around do not count


def test_words_that_are_there_more_than_once(p):
    with pytest.raises(SiteError, match="is in this text 2 times") as e:
        p["cat"]
    first, last = p.find("cat", 0), p.find("cat", -1)
    assert f"p[{first.start}], p[{last.start}]" in str(e.value)
    assert first.start < last.start and p.find("cat", 1).start == last.start
    assert said(p, first).strip() == said(p, last).strip() == "cat"
    with pytest.raises(SiteError, match="there is no occurrence 2"):
        p.find("cat", 2)
    assert len(p.find("a cat")) == 2                                      # the words around it say which


def test_whole_words_come_first(p):
    """"is" is a word of its own here, and inside "this": the word is meant."""
    s = p.find("is")
    assert said(p, s) == " is" and s.start > p.find("this").start
    assert said(p, p.find("hi")).strip() == "this"                        # only inside a word: that token


def test_words_that_are_not_there(p):
    with pytest.raises(SiteError, match="'dog' is not in this text"):
        p["dog"]
    with pytest.raises(SiteError, match="'cat' is: capitals count"):
        p["Cat"]
    with pytest.raises(SiteError, match="is not in this text"):
        p[""]
    with pytest.raises(TypeError, match="a piece of the text, not int"):
        p.find(3)


def test_overlapping_and_repeated_words(fm):
    said_ = spell(fm.tokenizer, fm.prompt("no no no no").token_ids)
    assert len(find(said_, "no no")) == 3 and len(find(said_, "no")) == 4


def test_an_edit_at_words(p):
    q, s = p.clone(), p.find("saw")
    p["saw"][2].resid_post = 0
    q[s.start:s.stop][2].resid_post = 0
    assert fp32_close(p[-1].logits.cpu(), q[-1].logits.cpu())


def test_words_of_a_generation_and_of_a_group(fm, p):
    g = p.generate(5)
    word = next((t for t in g.tokens[:-1] if g.tokens.count(t) == 1 and t.strip() and "�" not in t
                 and len(find(g._spelling(), t)) == 1), None)
    if word is not None:
        i = g.tokens.index(word)
        assert torch.equal(g[word][1].resid_post[-1], g[i][1].resid_post)
    last = g.tokens[-1]
    if last.strip() and "�" not in last and len(find(g._spelling(), last)) == 1 and g.find(last).stop == 5:
        with pytest.raises(SiteError, match="Generate one token more"):
            g[last]
    b = fm.prompts(["The capital of France is", "The capital of Italy is"])
    assert b[:]["capital"][1].resid_post.shape == (2, 1, fm.d_model)
    with pytest.raises(SiteError, match="'France' is not in this text"):
        b[:]["France"]


# -- what a hidden state says next -------------------------------------------------------------

def test_the_likeliest_words(p):
    chance, ids = p[-1].logits.softmax(-1).cpu().topk(3)
    got = p[-1].logits.words(3)
    assert [w for w, _ in got] == [p._model.tokenizer.decode([i]) for i in ids.tolist()]
    assert [c for _, c in got] == pytest.approx(chance.tolist(), abs=1e-4)
    assert len(p[-1].logits.words()) == 5


def test_the_words_of_a_layer_are_those_of_its_lens(p):
    chance, ids = witt.compute(p[-1][1].resid_post.lens().softmax(-1).topk(2))
    assert [c for _, c in p[-1][1].resid_post.words(2)] == pytest.approx(chance.tolist(), abs=1e-4)
    assert p[-1][1].resid_post.lens().words(2) == p[-1][1].resid_post.words(2)
    grid = p[-2:, :].resid_post.words(1)                                  # a list for each token, then layer
    assert len(grid) == 2 and all(len(row) == p._model.n_layers for row in grid)
    assert grid[1][1] == p[-1][1].resid_post.words(1)


def test_words_of_something_that_says_none(p):
    with pytest.raises(TypeError, match=r"say of which token: p\[-1\].logits.words\(\)"):
        p.words()
    for x in (p[-1][1].attn_out, p[-1][1].resid_post * 2, p[-1][1].resid_post[:5]):
        with pytest.raises(TypeError, match="words\\(\\) reads what a hidden state says next"):
            x.words()


def test_the_words_of_every_member_of_a_group(fm):
    b = fm.prompts(["The capital of France is", "The capital of Italy is"])
    assert b[:][-1].logits.words(2) == [b[0][-1].logits.words(2), b[1][-1].logits.words(2)]


# -- what a slip is told -----------------------------------------------------------------------

SLIPS = {
    'p["resid_post"]': (SiteError, "a hidden state of a token at a layer: name these first"),
    'p["logits"]': (SiteError, "as in p[-1].logits"),
    'p.resid_post': (AttributeError, "name these first, p[token][layer].resid_post"),
    'p[3].resid_post': (SiteError, "a hidden state at a layer (0 to "),
    'p[3]["resid_post"]': (SiteError, "name it before the module, p[3][layer].resid_post"),
    'p[3]["saw"]': (SiteError, "after the token comes the layer, a number from 0 to"),
    'p[3][1][2]': (SiteError, "after the token and the layer comes the module, by its name: p[3][1].resid_post"),
    'p[3][99].resid_post': (SiteError, "layer 99 out of range: this model has"),
    'p[1.5]': (TypeError, "counted in whole numbers"),
    'p[3][3 / 2]': (TypeError, "counted in whole numbers"),
    'p[1:3][1].resid_post[9]': (IndexError, "it picks a token, and p[1:3][1].resid_post has 2. "
                                            "Number 9 of each token is p[1:3][1].resid_post[..., 9]"),
    'p[1:3][1].resid_post[9] = 0': (IndexError, "index 9 is out of bounds for an axis of size 2: it picks a token"),
    'p[3][:].resid_post[99]': (IndexError, "it picks a layer, and p[3][0:"),
    'p.tokenz': (AttributeError, "a Prompt has no 'tokenz': did you mean tokens or token_ids?"),
    'p.colour': (AttributeError, "it has clone, edits, find, generate, "),
    'p.undo()': (AttributeError, "m.prompt(p.text) starts again"),
    'p.next_words()': (AttributeError, "what may come next is p[-1].logits.words()"),
    'p["saw"].tokens': (AttributeError, "'tokens' is of the whole text: p.tokens"),
    'p[3][1].generate(5)': (AttributeError, "'generate' is of the whole text: p.generate"),
    'b.colour': (AttributeError, "a PromptGroup has no 'colour': it has "),
    'm.generate("The cat", 5)': (AttributeError, "m.prompt(text).generate(10).text goes on"),
    'm.layers': (AttributeError, "m.n_layers is how many"),
    'm.chat(["Hello", "Hi"])': (TypeError, "a chat is a list of messages, [{"),
    'm.chat({"role": "user", "content": "Hello"})': (TypeError, "a chat is a list of messages, [{"),
    'm.promt("The cat")': (AttributeError, "a Model has no 'promt': did you mean prompt or prompts?"),
    'p[3][1].resid_pots': (SiteError, "unknown module 'resid_pots' (did you mean resid_post"),
    'p[3][1].mlp': (SiteError, "unknown module 'mlp' (did you mean mlp_act or mlp_out?)"),
    'p[3][1].resid_pots = 0': (SiteError, "unknown module 'resid_pots' (did you mean resid_post"),
    'b[:][3][1].resid_pots = 0': (SiteError, "unknown module 'resid_pots'"),
    'p[3].hidden = 0': (AttributeError, "'hidden': an address has no values until it names a module"),
    'p[3][1] + 1': (TypeError, "names no module yet, so it has no value: p[3][1].resid_post has one"),
    'p[3] = 0': (TypeError, "say which hidden state to set: p[3][layer].resid_post = ..."),
    'p["saw"] = "ate"': (TypeError, "the words of a prompt stay as they are"),
    'p[3][1].resid_post = "happy"': (TypeError, "m.prompt('happy')[-1][1].resid_post"),
    'p[3][1].resid_post += "happy"': (TypeError, "a hidden state is numbers, and 'happy' is text"),
    'p[3][1].resid_post = [1, 2, 3]': (ValueError, "does not broadcast to p"),
    'p[3][1].resid_post = p[1:3][1].resid_post': (ValueError, "take one of them, value[-1] for the last"),
    'p[1:5][1].resid_post = p[1:3][1].resid_post': (ValueError, "and each token gets it"),
    'p[len(p)][1].resid_post + 0': (CompileError, "a generation of the prompt will produce it. Edit it here"),
    'p.generate("10")': (TypeError, "a whole number, as in p.generate(10), not '10'"),
    'p.generate(5.0)': (TypeError, "a whole number, as in p.generate(10), not 5.0"),
    'p.generate(3) + "!"': (TypeError, "and its text is .text"),
    'p.generate(3)[2][1].resid_post': (IndexError, "is the last one made, which the model never read"),
    'm.prompt(["The cat", "The dog"])': (TypeError, "a prompt is one text; several are m.prompts([...])"),
    'm.prompts("The cat")': (TypeError, "a list of texts, m.prompts(['The cat', ...]); of one text it is m.prompt("),
    'b["cat"]': (TypeError, "say first which prompts of the group: g[:]['cat'] is of all of them"),
    'b["resid_post"]': (TypeError, "g[:][token][layer].resid_post is that of every prompt"),
}


@pytest.mark.parametrize("line", SLIPS)
def test_what_a_slip_is_told(fm, p, line):
    error, message = SLIPS[line]
    with pytest.raises(error) as e:
        exec(line, {"p": p, "b": fm.prompts([TEXT, TEXT]), "m": fm})
    assert message in str(e.value)


def test_a_slip_in_the_name_of_an_operation(p):
    with pytest.raises(AttributeError) as e:
        p[3][1].resid_post.word()
    assert e.value.name == "word" and "words" in dir(e.value.obj)       # Python adds: Did you mean: 'words'?


def test_a_note_of_ones_own_on_a_prompt(p):
    p.note = "clean"                              # an object of the user's, as any other
    assert p.note == "clean" and not hasattr(p.clone(), "note")


def test_a_slip_in_loading_a_model(model_name, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)             # as where it is not installed
    monkeypatch.setitem(sys.modules, "sglang", None)
    for engine in ("vllm", "sglang"):
        with pytest.raises(ModuleNotFoundError, match=f"needs the package {engine}, which is not installed"):
            witt.load(model_name, engine=engine, dtype="bfloat16")
    with pytest.raises(OSError, match="there is no model 'Qwen3-0.6B', neither a folder here"):
        monkeypatch.setattr("transformers.AutoConfig.from_pretrained", _unknown)
        witt.load("Qwen3-0.6B", device="cpu")
    with pytest.raises(ValueError, match="there is no device 'gpu': 'cuda' is an NVIDIA GPU"):
        witt.load(model_name, device="gpu")


def _unknown(name, **_):
    raise OSError(f"{name} is not a local folder and is not a valid model identifier listed on "
                  "'https://huggingface.co/models'")


def test_an_edit_no_run_reaches_is_mentioned(p):
    """Token ``len(p) + 20`` of a generation that ends long before."""
    n = len(p)
    p[n + 20][1].resid_post += 1.0
    with pytest.warns(UserWarning, match=f"changes nothing here: the prompt has {n} tokens"):
        p.generate(5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p.generate(25)                                                    # this one gets there
        q = p._model.prompt(TEXT)
        q[witt.GEN][1].resid_post += 1.0
        q.generate(2)


def test_what_a_name_shows(fm, p):
    """What the interpreter answers to a name: which text it is, and nothing runs for it."""
    word = p.tokens[2]
    assert repr(p[2]) == f"ActivationRef({p.id}[2] @v0: {word!r})"
    assert repr(p[2][5]) == f"ActivationRef({p.id}[2][5] @v0: {word!r})"
    assert repr("".join(p.tokens[1:4])) in repr(p[1:4]) and repr(TEXT) in repr(p[:])
    assert f"{p.tokens[0]!r}, {p.tokens[-1]!r})" in repr(p[[0, -1]])
    assert repr(p[witt.GEN][1]) == f"ActivationRef({p.id}[{len(p)}:][1] @v0)"      # not known yet
    g = p.generate(4)
    assert repr(g[1:3]) == f"ActivationRef({g._label()}[{len(p) + 1}:{len(p) + 3}] @v0)" and g._ids is None
    g.text
    assert repr("".join(g.tokens[1:3])) in repr(g[1:3][5])
    long = fm.prompt("a very long text " * 20)
    assert repr(long[:]).endswith("...')") and len(repr(long[:])) < 90
    group = fm.prompts([f"text {i}" for i in range(10)])
    assert "'text 0'" in repr(group) and "'text 9'" not in repr(group) and "and 2 more" in repr(group)
    assert repr(word) in repr(fm.prompts([TEXT, TEXT])[:][2])


def test_generations_show_their_text(fm, p):
    g = p.generate(3)
    assert repr(g.text) in repr(g) and "3 tokens" in repr(g)
    b = fm.prompts([TEXT, "Another text"]).generate(2)
    assert all(repr(t) in repr(b) for t in b.texts)


# -- a loop of single looks --------------------------------------------------------------------

def hints(fn) -> list:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn()
    return [str(w.message) for w in caught if "this line has run the model" in str(w.message)]


def test_a_loop_that_runs_the_model_for_every_look_is_told_once(fm):
    def values():
        for i in range(LOOKS + 5):
            fm.prompt(f"number {i}")[-1][1].resid_post.norm().item()

    def generations():
        return [fm.prompt(f"text {i}").generate(1).text for i in range(LOOKS + 5)]
    (one,), (other,) = hints(values), hints(generations)
    assert "witt.compute(the_list)" in one and "m.prompts([text, text, ...]).generate(n).texts" in other


def test_no_hint_where_nothing_could_be_together(fm):
    def few():
        for i in range(LOOKS - 1):
            fm.prompt(f"few {i}")[-1][1].resid_post.norm().item()

    def together():
        for i in range(LOOKS + 5):
            witt.compute([fm.prompt(f"a {i}")[-1].logits.max(), fm.prompt(f"b {i}")[-1].logits.max()])

    def known():
        h = fm.prompt(TEXT)[-1][1].resid_post
        for i in range(3 * LOOKS):
            h[i % 8].item()

    def training():
        v = torch.zeros(fm.d_model, requires_grad=True)
        for _ in range(LOOKS + 5):
            q = fm.prompt("a b c")
            q[-1][1].resid_post += v
            q[-1].logits.log_softmax(-1)[5].backward()

    def typed():
        console = code.InteractiveConsole({"m": fm})
        for i in range(LOOKS + 5):
            console.push(f"x = m.prompt('typed {i}')[-1].logits.max().item()")
    for fn in (few, together, known, training, typed):
        assert hints(fn) == [], fn.__name__


def test_a_text_is_a_chat_of_one_message(fm):
    if fm.tokenizer.chat_template is None:
        pytest.skip("this tokenizer has no chat template")
    assert fm.chat("hello").token_ids == fm.chat([{"role": "user", "content": "hello"}]).token_ids
