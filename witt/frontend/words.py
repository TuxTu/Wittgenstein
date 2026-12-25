"""
Words: tokens as the text they are, and text as the tokens it is.

    p.tokens                       ['The', ' E', 'iff', 'el', ' Tower', ' is']
    p.find("Eiffel Tower")         Span(1:5): the tokens these words are
    p["Eiffel Tower"][12]          the same, as the tokens of an address
    p[-1].logits.words()           [(' in', 0.61), ...]: the likely next tokens
    p[-1][12].resid_post.words()   ... if this layer were the last one
"""
from __future__ import annotations

import re
from typing import Any, List, NamedTuple, Sequence, Tuple

from ..errors import SiteError


class Spelled(NamedTuple):
    """Tokens as text."""
    pieces: List[str]                     # the text each token contributes
    places: List[Tuple[int, int]]         # ... and which characters of ``text`` it is
    text: str                             # all of it


def spell(tokenizer, ids: Sequence[int]) -> Spelled:
    """Tokens as the text they are. The pieces join to the decoded text: a
    leading space stays with its word whatever the vocabulary writes it as
    (``Ġ``, ``▁``). A character split over several tokens is in the piece of
    the last of them; the ones before it end in ``�``, and its place is theirs too."""
    def decode(a: int, b: int) -> str:
        return tokenizer.decode(list(ids[a:b]), skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    out: List[str] = []
    places: List[Tuple[int, int]] = []
    text: List[str] = []
    start = read = at = 0                 # ids[start:read]: spelled, up to character ``at``; read as context
    shown = 0                             # characters after ``at`` that tokens since then have shown
    for i in range(len(ids)):
        before, now = decode(start, read), decode(start, i + 1)
        new = now[len(before):] if now.startswith(before) else decode(read, i + 1)
        whole = new.rstrip("�") if i + 1 < len(ids) else new
        if whole != new:                  # its last character is not whole yet
            out.append(whole[shown:] + "�")
            places.append((at + min(shown, len(whole)), at + len(whole) + 1))
            shown = max(shown, len(whole))
            continue
        while i > read and new[shown:shown + 1] == "�":        # it was one after all, an earlier token's
            shown += 1
        out.append(new[shown:])
        places.append((at + shown, at + len(new)))
        text.append(new)
        start, read, at, shown = read, i + 1, at + len(new), 0
    return Spelled(out, places, "".join(text))


def pieces(tokenizer, ids: Sequence[int]) -> List[str]:
    """Each token as the text it contributes (``spell``)."""
    return spell(tokenizer, ids).pieces


def find(said: Spelled, words: str) -> List[Tuple[int, int]]:
    """The runs of tokens (first, end) that ``words`` are in a text: where they
    stand as whole words, or, if they do so nowhere, wherever they are part of
    one. A token partly in them is in the run whole."""
    text = said.text
    words = words.strip() or words                       # the space before a word is in its token
    found = [m.start() for m in re.finditer(f"(?={re.escape(words)})", text)] if words else []

    def whole(a: int) -> bool:
        b = a + len(words)
        return not (_inside(text, a) or _inside(text, b))
    runs: List[Tuple[int, int]] = []
    for a in [a for a in found if whole(a)] or found:
        toks = [i for i, (x, y) in enumerate(said.places) if x < a + len(words) and y > a]
        run = (toks[0], toks[-1] + 1)
        if run not in runs:
            runs.append(run)
    return runs


def _inside(text: str, i: int) -> bool:
    """Whether position ``i`` is within a word."""
    return 0 < i < len(text) and _letter(text[i - 1]) and _letter(text[i])


def _letter(c: str) -> bool:
    return c.isalnum() or c == "_"


def written(run: Tuple[int, int]) -> str:
    """A run of tokens as it is written in brackets."""
    a, b = run
    return str(a) if b == a + 1 else f"{a}:{b}"


def not_there(words: str, text: str) -> SiteError:
    short = text if len(text) <= 80 else text[:77] + "..."
    near = re.search(re.escape(words.strip()), text, re.IGNORECASE) if words.strip() else None
    hint = f" ({near.group()!r} is: capitals count)" if near else ""
    return SiteError(f"{words!r} is not in this text{hint}: {short!r}")


def several(words: str, runs: Sequence[Tuple[int, int]]) -> SiteError:
    where = [f"p[{written(r)}]" for r in runs[:6]] + (["..."] if len(runs) > 6 else [])
    return SiteError(f"{words!r} is in this text {len(runs)} times: {', '.join(where)}. Say which, by the "
                     f"numbers of its tokens, or with the words around it; p.find({words!r}, 0) is the first")


def likely(ref, k: int) -> list:
    """The ``k`` most likely next tokens of logits, or of a residual stream read
    as if its layer were the last: (text, chance) pairs, most likely first; a
    list of them for each token and layer the ref has."""
    from ..core.sites import STREAM_MODULES
    from . import pushdown
    if ref._is_address:
        raise TypeError("say of which token: p[-1].logits.words() is what comes after the last one, "
                        "p[token][layer].resid_post.words() what a layer would say after a token")
    if ref._group is not None:
        return [likely(m, k) for m in ref._group]
    red = pushdown._of(ref)
    loc = red.loc if red is not None else None
    if loc is not None and red.post is None and not red.lens and loc.module in STREAM_MODULES and not loc.cols:
        ref = ref.lens()
    elif loc is None or red.post is not None or not (red.lens or loc.module == "logits") or loc.cols:
        what = "a value computed from activations" if loc is None else loc.label()
        raise TypeError(f"words() reads what a hidden state says next: of p[tokens].logits, or of the "
                        f"residual stream at a layer ({', '.join(sorted(STREAM_MODULES))}), not of {what}")
    chance, ids = ref._model.compute(ref.softmax(-1).topk(k))
    decode = ref._model.tokenizer.decode

    def pairs(c: Any, i: Any) -> list:
        if i and isinstance(i[0], list):
            return [pairs(a, b) for a, b in zip(c, i)]
        return [(decode([t]), round(x, 4)) for x, t in zip(c, i)]
    return pairs(chance.tolist(), ids.tolist())
