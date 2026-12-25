"""Chats: where each message is, and a conversation that goes on. A chat is always
what its template makes of its messages; its edits stay on the tokens they were
made on; what is computed of the tokens two chats begin with is not computed
again. (The tiny models have Qwen3's template, which drops the reasoning of an
earlier answer once a user message follows it.)"""
import dataclasses

import pytest
import torch

import witt
from conftest import fp32_close, made_to_say
from witt import ir

ASK = {"role": "user", "content": "What is the capital of Australia? Think."}
ANSWER = "<think>\nSydney is larger, but that is not it.\n</think>\n\nIt is Canberra."


@pytest.fixture(autouse=True)
def template(fm):
    if getattr(fm.tokenizer, "chat_template", None) is None:
        pytest.skip("no chat template")


def noise(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def said(c, span):
    return c._model.tokenizer.decode(c.token_ids[span.start:span.stop])


def as_new(c):
    """A prompt of the same tokens and edits, with nothing computed yet."""
    q = c._model.prompt(c.token_ids)
    for p in c._ir_prompt.patches:
        region = dataclasses.replace(p.region, prompt=q.id)
        q._ir_prompt.patches.append(dataclasses.replace(p, region=region, mark=ir.Mark()))
    q._keep = list(c._keep)
    return q


def check(c, messages=None):
    """The chat has the tokens of its messages, and its activations are those of
    a prompt that kept nothing from the chats before."""
    if messages is not None:
        asks = messages[-1]["role"] != "assistant"
        new = c._model.chat(messages, add_generation_prompt=asks)
        assert c.token_ids == new.token_ids
        assert [repr(s) for s in c.messages] == [repr(s) for s in new.messages]
    q = as_new(c)
    for module in ("resid_post", "mlp_out"):
        assert fp32_close(getattr(c[:][:], module).cpu(), getattr(q[:][:], module).cpu(), 3e-4)
    assert fp32_close(c.logprob().cpu(), q.logprob().cpu(), 1e-3)


# -- where a message is -----------------------------------------------------------------------

def test_a_message_is_not_mistaken_for_the_markers_around_it(fm):
    texts = ["a", "s", "user", "im"]                        # all are in "<|im_start|>user", "assistant"
    c = fm.chat([{"role": r, "content": t} for r, t in zip(("system", "user", "assistant", "user"), texts)])
    assert [said(c, s) for s in c.messages] == texts
    assert (said(c, c.system[0]), said(c, c.assistant[0])) == ("a", "user")


@pytest.mark.parametrize("message", [
    {"role": "assistant", "content": ANSWER},
    {"role": "assistant", "content": "It is Canberra.",
     "reasoning_content": "Sydney is larger, but that is not it."}])
def test_an_answer_and_its_reasoning_are_two_spans(fm, message):
    c = fm.chat([ASK, message], add_generation_prompt=False)
    a = c.assistant[0]
    assert said(c, a) == "It is Canberra."
    assert said(c, a.reasoning).strip() == "Sydney is larger, but that is not it."
    assert c.user[0].reasoning is None and a.reasoning.stop <= a.start
    assert c[a.reasoning][2].resid_post.shape == (len(a.reasoning), fm.d_model)
    d = c.add_user("Sure?")                                 # the template drops it
    assert d.assistant[0].reasoning is None and said(d, d.assistant[0]) == "It is Canberra."
    check(d, [ASK, message, {"role": "user", "content": "Sure?"}])


# -- the conversation goes on --------------------------------------------------------------------

def test_a_longer_chat_has_the_tokens_of_its_messages(fm):
    talk = [ASK]
    c = first = fm.chat(talk)
    for add, message in [
            (lambda c: c.add_assistant("It is Canberra."), {"role": "assistant", "content": "It is Canberra."}),
            (lambda c: c.add_user("And of Peru?"), {"role": "user", "content": "And of Peru?"}),
            (lambda c: c.add_assistant("Lima.", reasoning_content="Easy."),
             {"role": "assistant", "content": "Lima.", "reasoning_content": "Easy."}),
            (lambda c: c.add_system("Be brief."), {"role": "system", "content": "Be brief."}),
            (lambda c: c.add({"role": "user", "content": "Bye"}), {"role": "user", "content": "Bye"})]:
        d, talk = add(c), [*talk, message]
        assert type(d) is witt.Chat and d is not c and d.chat_messages == talk
        check(d, talk)
        c = d
    assert first.chat_messages == [ASK] and len(c.user) == 3      # each chat stays as it was


def test_edits_stay_on_their_tokens(fm):
    v, rows = noise(fm.d_model, seed=1) * 3, noise(40, fm.d_model, seed=2)
    c = fm.chat([ASK])
    n = len(c.user[0])
    c[c.user[0]][2].resid_post = rows[:n]                         # a row for each of its tokens
    c[witt.ALL][1].mlp_out *= 0.5
    c[-1][3].resid_post += v                                      # the last token of the invitation to answer
    d = c.add_assistant(ANSWER)
    a = d.assistant[0]
    d[a][3].resid_post = rows[:len(a)]
    d[a.reasoning][3].resid_post += v
    k = len(a.reasoning)
    d[[a.reasoning.start, a.start, a.stop - 1]][4].resid_post = rows[:3]
    check(d)
    e = d.add_user("And of Peru?")                                # its reasoning goes, the answer moves
    b = e.assistant[0]
    assert b.start == a.start - (a.start - b.start) < a.start and len(b) == len(a) and k
    check(e)
    assert fp32_close(e[e.user[0]][2].resid_post.cpu(), rows[:n])
    assert fp32_close(e[b][3].resid_post.cpu(), rows[:len(a)])    # each token its own row still
    assert fp32_close(e[[b.start, b.stop - 1]][4].resid_post.cpu(), rows[1:3])
    where = [r.tokens for r in e.edits]
    assert where[1] == ir.Slice(0, None)                          # witt.ALL: the new tokens too
    assert len(e.edits) == len(d.edits) - 1                       # the edit of the reasoning went with it


def test_an_unanswered_invitation_moves_to_the_end(fm):
    v = noise(fm.d_model) * 3
    c = fm.chat([ASK])
    c[-1][1].resid_post += v
    d = c.add_user("Hello?")
    assert [r.tokens for r in d.edits] == [ir.Index(len(d) - 1)] and d.token_ids[-1] == c.token_ids[-1]
    check(d)
    c = fm.chat([ASK])                                            # all of it: its first token too, though the
    c[-3:][1].resid_post += noise(3, fm.d_model)                  # new message begins with an equal one there
    assert c.tokens[-3] == "<|im_start|>" == fm.chat([ASK]).add_user("Hello?").tokens[len(c) - 3]
    d = c.add_user("Hello?")
    assert [r.tokens for r in d.edits] == [ir.Slice(len(d) - 3, len(d))]
    check(d)
    c = fm.chat([ASK]).add_assistant(ANSWER).add_system("Be brief.")        # and when an answer before it
    c[-3:][1].resid_post += noise(3, fm.d_model)                            # gets shorter: everything moves
    d = c.add_user("Hello?")
    assert c.assistant[0].reasoning is not None and d.assistant[0].reasoning is None
    assert [r.tokens for r in d.edits] == [ir.Slice(len(d) - 3, len(d))]
    check(d)


def test_an_edit_of_what_is_generated(fm):
    """``witt.GEN``: the tokens generated under it, and those the next chat generates."""
    v = noise(fm.d_model) * 3
    c = fm.chat([ASK])
    c[witt.GEN][2].resid_post += v
    ids = made_to_say(fm, c, "It is Canberra.")
    g = c.generate(30, stop=True)
    assert g.token_ids == ids
    d = c.add_assistant(g)
    a = d.assistant[0]                                            # after an empty <think></think>, which
    assert a.start > len(c)                                       # the template puts before it: not generated
    assert d.token_ids[a.start:a.stop + 1] == ids
    steer = [r.tokens for r in d.edits if r.module == "resid_post"]
    assert steer == [ir.Slice(a.start, a.stop + 1), ir.Slice(len(d), None)]
    one_by_one = [r.tokens.i for r in d.edits if r.module == "final_norm"]
    assert one_by_one == [len(c) - 1, *range(a.start, a.stop)]    # each moved with its token
    check(d)
    t = c.add_assistant("It is Canberra.")                        # written, not generated
    assert [r.tokens for r in t.edits if r.module == "resid_post"] == [ir.Slice(len(t), None)]
    check(t)
    e = d.add_user("And of Peru?")
    assert [r.tokens for r in e.edits if r.module == "resid_post"][-1] == ir.Slice(len(e), None)
    check(e)


def test_an_answer_is_not_computed_again(fm):
    c = fm.chat([ASK])
    c[c.user[0]][2].resid_post += noise(len(c.user[0]), fm.d_model)
    c[witt.GEN][3].resid_post += noise(fm.d_model, seed=1)
    ids = made_to_say(fm, c, ANSWER)
    prompt = c[:][1:5].resid_post.cpu()
    g = c.generate(60, stop=True)
    answer = g[:][1:5].resid_post.cpu()
    d = c.add_assistant(g)
    n = len(c) + len(ids) - 1                                     # the last token was not fed back
    assert d.token_ids[:n + 1] == c.token_ids + ids
    assert said(d, d.assistant[0]) == "It is Canberra." and "Sydney" in said(d, d.assistant[0].reasoning)
    got = d[:n][1:5].resid_post.cpu()
    if not fm.spec.rope_by_length:
        assert not fm.last.executed                               # nothing ran for them
        assert torch.equal(got, torch.cat([prompt, answer]))
    check(d)
    e = d.add_user("And of Peru?")
    assert fp32_close(e[:len(c)][1:5].resid_post.cpu(), prompt)
    assert not fm.last.executed or fm.spec.rope_by_length         # the first turn, neither
    check(e)


def test_continuous_thoughts_are_not_the_states_of_an_answer(fm):
    """A generation with ``latent`` was fed states, so what it computed is not
    of the tokens it is written down as: the new chat computes those."""
    c = fm.chat([ASK])
    ids = made_to_say(fm, c, ANSWER)
    g = c.generate(len(ids), latent=4)
    fed = g[:][1:5].resid_post.cpu()
    d = c.add_assistant(g)
    assert g.token_ids == ids == d.token_ids[len(c):len(c) + len(ids)]
    got = d[len(c):len(c) + len(fed)][1:5].resid_post.cpu()
    assert float((got - fed).abs().max()) > 0.1
    check(d)


@pytest.mark.parametrize("say", ["It is Canberra.", ANSWER])       # ANSWER brings reasoning of its own
def test_reasoning_given_with_a_generated_answer_was_not_generated(fm, say):
    c = fm.chat([ASK])
    c[witt.GEN][2].resid_post += noise(fm.d_model) * 3
    ids = made_to_say(fm, c, say)
    d = c.add_assistant(c.generate(30, stop=True), reasoning_content="Not Sydney.")
    a = d.assistant[0]
    assert said(d, a.reasoning).strip() == "Not Sydney." and d.token_ids[a.start:a.stop + 1] == ids
    steer = [r.tokens for r in d.edits if r.module == "resid_post"]
    assert steer == [ir.Slice(a.start, a.stop + 1), ir.Slice(len(d), None)]
    one_by_one = [r.tokens.i for r in d.edits if r.module == "final_norm"]
    assert one_by_one == [len(c) - 1, *range(a.start, a.stop)]
    check(d)
    e = d.add_user("And of Peru?")                                # the given reasoning is left out
    b = e.assistant[0]
    assert e.token_ids[b.start:b.stop] == ids[:-1]
    one_by_one = [r.tokens.i for r in e.edits if r.module == "final_norm"]
    assert one_by_one == [len(c) - 1, *range(b.start, b.stop)]    # its first token too, where <think> was before
    check(e)


def test_an_edit_of_a_token_that_did_not_come_goes_with_the_answer(fm):
    """An edit of the 7th generated token, under which an answer was generated that
    ended before it (one of them at once: the new chat shows nothing of it), is
    not an edit of the next answer."""
    for say in ("", "Yes."):
        c = fm.chat([ASK])
        c[len(c) + 6][2].resid_post += noise(fm.d_model)
        c[witt.GEN][3].resid_post += noise(fm.d_model)
        made_to_say(fm, c, say)
        g = c.generate(9, stop=True)
        c[len(c) + 6][1].resid_post += noise(fm.d_model)          # made after it: of the next one
        d = c.add_assistant(g).add_user("And of Peru?")
        edits = {r.layers: r.tokens for r in d.edits if r.module == "resid_post"}
        assert edits == {ir.Index(3): ir.Slice(len(d), None), ir.Index(1): ir.Index(len(d) + 6)}
        check(d)


def test_an_answer_in_tokens_the_tokenizer_would_not_choose(fm):
    """What a random model says reads back as other tokens. The chat has those,
    and an edit of generated tokens is of the whole answer."""
    v = noise(fm.d_model) * 3
    c = fm.chat([ASK])
    c[witt.GEN][2].resid_post += v
    g = c.generate(12, temperature=1.0, seed=5)
    g[:][3].resid_post.cpu()
    d = c.add_assistant(g)
    check(d, [ASK, {"role": "assistant", "content": g.text}])
    covered = [r.tokens for r in d.edits][0]
    assert covered.start <= d.assistant[0].start and covered.stop >= d.assistant[0].stop


def test_blocked_attention_stays_on_its_keys(fm):
    layer = next((l for l in range(fm.n_layers) if fm.spec.missing(l, "attn_pattern") is None), None)
    c = fm.chat([ASK]).add_assistant(ANSWER)
    a = c.assistant[0]
    keys = [a.start, a.start + 1]
    c[a.stop - 1][layer].attn_pattern.block_(keys)                # the answer's last token to its first two
    d = c.add_user("And of Peru?")
    b = d.assistant[0]
    pattern = d[b.stop - 1][layer].attn_pattern.cpu()
    assert float(pattern[:, [b.start, b.start + 1]].abs().max()) == 0.0
    assert float(pattern[:, b.start - 1].min()) > 0.0             # the token before is attended to
    check(d)


def test_a_clone_of_a_chat_is_a_chat(fm):
    c = fm.chat([ASK]).add_assistant(ANSWER)
    c[c.assistant[0]][1].resid_post *= 0.5
    q = c.clone()
    assert type(q) is witt.Chat and [repr(s) for s in q.messages] == [repr(s) for s in c.messages]
    assert said(q, q.assistant[0].reasoning) == said(c, c.assistant[0].reasoning)
    q[q.user[0]][1].resid_post *= 0.0
    assert len(c.edits) == 1 and len(q.edits) == 2
    check(q.add_user("And of Peru?"))


def test_a_reply_must_be_this_chats_to_keep_its_edits(fm):
    c, other = fm.chat([ASK]), fm.chat([{"role": "user", "content": "Hi"}])
    c[witt.GEN][2].resid_post += noise(fm.d_model)
    g = other.generate(5, temperature=1.0, seed=1)
    d = c.add_assistant(g)                                        # another chat's: a text
    assert [r.tokens for r in d.edits] == [ir.Slice(len(d), None)]
    check(d, [ASK, {"role": "assistant", "content": g.text}])


def test_a_chat_shows_its_messages(fm):
    c = fm.chat("Who are you?").add_assistant("A cat.").add_user("Really? " * 20)
    first, *said = repr(c).split(",\n")
    assert first == f"Chat({c.id} @v0, {len(c)} tokens"
    assert [s.strip() for s in said[:2]] == ["user: 'Who are you?'", "assistant: 'A cat.'"]
    assert said[2].strip().startswith("user: 'Really? Really?") and said[2].endswith("...')")
