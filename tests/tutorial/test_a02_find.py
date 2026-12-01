"""A02 extension (tutorial/02-frontend.md, part 2): ``Prompt.find``.

``prompt.find(text, occurrence=0) -> Span``: the tokens that cover the
``occurrence``-th match of ``text`` in the prompt's text (matches may overlap;
counting from 0), found from the tokenizer's character offsets, as chat
message spans are. The span is labelled with ``text`` and binds the token axis
like any span. A chat searches its rendered text. A prompt made from token ids
has no text: ValueError, as for a text that does not occur that often.
"""
import pytest

import witt


def _decoded(fm, p, span):
    return fm.tokenizer.decode(p.token_ids[span.start:span.stop])


def test_find_covers_the_text(fm):
    p = fm.prompt("The Eiffel Tower is in the city of Paris, near the Tower bridge")
    s = p.find("Eiffel Tower")
    assert isinstance(s, witt.Span) and s.label == "Eiffel Tower"
    assert _decoded(fm, p, s).strip() == "Eiffel Tower"
    assert s.start >= 1 and len(s) >= 2


def test_occurrences_count_from_zero(fm):
    p = fm.prompt("The Eiffel Tower is in the city of Paris, near the Tower bridge")
    first, second = p.find("Tower"), p.find("Tower", occurrence=1)
    assert second.start > first.start
    assert _decoded(fm, p, second).strip() == "Tower"
    with pytest.raises(ValueError):
        p.find("Tower", occurrence=2)


def test_overlapping_matches_count(fm):
    p = fm.prompt("aaaa")
    p.find("aa", occurrence=2)                    # at characters 0, 1 and 2
    with pytest.raises(ValueError):
        p.find("aa", occurrence=3)


def test_a_part_of_a_token_selects_the_whole_token(fm):
    p = fm.prompt("The Eiffel Tower is in the city of Paris")
    s = p.find("iff")
    assert "iff" in _decoded(fm, p, s)


def test_a_found_span_selects_tokens(fm):
    p = fm.prompt("The Eiffel Tower is in the city of Paris")
    s = p.find("Eiffel Tower")
    a, b = witt.compute(p[s][1].resid_post, p[s.start:s.stop][1].resid_post)
    assert a.shape == (len(s), fm.spec.hidden_size) and (a == b).all()
    assert p[s[-1]][1].resid_post.shape == (fm.spec.hidden_size,)


def test_find_in_a_chat_searches_the_rendered_text(fm):
    if not getattr(fm.tokenizer, "chat_template", None):
        pytest.skip("the tokenizer has no chat template")
    c = fm.chat([{"role": "user", "content": "Is Canberra the capital of Australia?"}])
    s = c.find("Canberra")
    assert _decoded(fm, c, s).strip() == "Canberra"
    assert c.user[0].start <= s.start and s.stop <= c.user[0].stop


def test_missing_text_and_textless_prompts(fm):
    p = fm.prompt("The Eiffel Tower is in the city of Paris")
    with pytest.raises(ValueError):
        p.find("Colosseum")
    q = fm.prompt(p.token_ids)
    with pytest.raises(ValueError, match="text"):
        q.find("Eiffel")
