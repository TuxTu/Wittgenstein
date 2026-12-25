"""A02 (tutorial/02-frontend.md), rebuild checks for ``words.find``: which tokens
some words of a text are, behind ``p.find("Eiffel Tower")`` and ``p["Eiffel Tower"]``.

``find(said, words) -> [(first, end), ...]``: ``said.text`` is the text and
``said.places`` the characters each token is. Matches that stand as whole words
count, and only if there is none do the others; they may overlap; a token partly
in a match is in its run whole; a run is listed once.
"""
import random

import pytest

from witt.frontend.words import Spelled, find, spell


def tokens(*pieces) -> Spelled:
    """A text cut into these tokens."""
    places, at = [], 0
    for p in pieces:
        places.append((at, at + len(p)))
        at += len(p)
    return Spelled(list(pieces), places, "".join(pieces))


def test_the_tokens_that_cover_the_words():
    said = tokens("The", " E", "iff", "el", " Tower", " is", " tall")
    assert find(said, "Eiffel Tower") == [(1, 5)]
    assert find(said, " Eiffel") == find(said, "Eiffel") == [(1, 4)]      # the space is in the word's token
    assert find(said, "Colosseum") == find(said, "eiffel") == []


def test_whole_words_come_first_and_parts_only_without_them():
    said = tokens("This", " is", " the", " theme", ".")
    assert find(said, "is") == [(1, 2)]                                    # not the end of "This"
    assert find(said, "the") == [(2, 3)]
    assert find(said, "hem") == [(3, 4)]                                   # a part of a token: all of it
    assert find(said, "s t") == [(1, 3)]
    assert find(tokens("a_b", " b"), "b") == [(1, 2)]                      # as in a name, _ is a letter


def test_every_match_counts_and_a_run_once():
    assert find(tokens("a", "a", "a", "a"), "aa") == [(0, 2), (1, 3), (2, 4)]
    assert find(tokens("aaaa"), "aa") == [(0, 1)]
    assert find(tokens("no", " no", ",", " no"), "no") == [(0, 1), (1, 2), (3, 4)]


def test_against_the_definition():
    """Texts cut anywhere, searched for anything in them."""
    r = random.Random(0)
    for _ in range(400):
        text = "".join(r.choice("ab ._") for _ in range(r.randint(1, 14)))
        cuts = sorted({0, len(text)} | {r.randrange(len(text)) for _ in range(5)})
        said = tokens(*(text[a:b] for a, b in zip(cuts, cuts[1:])))
        a = r.randrange(len(text))
        words = text[a:a + r.randint(1, 4)]
        w = words.strip() or words
        at = [i for i in range(len(text)) if text.startswith(w, i)]

        def inside(i):
            return 0 < i < len(text) and all(c.isalnum() or c == "_" for c in text[i - 1:i + 1])
        at = [i for i in at if not inside(i) and not inside(i + len(w))] or at
        want = []
        for i in at:
            touched = [t for t, (x, y) in enumerate(said.places) if set(range(x, y)) & set(range(i, i + len(w)))]
            if (run := (touched[0], touched[-1] + 1)) not in want:
                want.append(run)
        assert find(said, words) == want, (said.pieces, words)


def test_in_a_prompt_and_in_a_chat(fm):
    p = fm.prompt("The Eiffel Tower is in the city of Paris")
    s = p.find("Eiffel Tower")
    assert "".join(p.tokens[s.start:s.stop]).strip() == "Eiffel Tower"
    assert find(spell(fm.tokenizer, p.token_ids), "Eiffel Tower") == [(s.start, s.stop)]
    if not getattr(fm.tokenizer, "chat_template", None):
        pytest.skip("the tokenizer has no chat template")
    c = fm.chat([{"role": "user", "content": "Is Canberra the capital of Australia?"}])
    s = c.find("Canberra")                                                 # in the rendered text
    assert c.user[0].start <= s.start and s.stop <= c.user[0].stop
