"""
Chats: a prompt rendered by the model's chat template, with message spans.

    c = m.chat([{"role": "user", "content": "Is Canberra the capital?"}])
    c.user[0]                          # Span of the first user message's content
    c[c.user[0]][10].resid_post        # every token of it, layer 10
    c[c.user[0][-1]][10].resid_post    # its last token

A span binds the token axis (strict left-to-right addressing); selecting within
a span is ``span[i]`` / ``span[a:b]``, before binding (design record §6). Spans
cover exactly the message content, not the role markers around it.

The conversation goes on in a new chat, which keeps the edits of this one and
what is kept of the tokens they share (``carry.py``):

    g = c.generate(512, stop=True)     # the model's answer, up to its end
    c = c.add_assistant(g).add_user("And of Peru?")
    c.assistant[0]                     # the answer's span, without its reasoning
    c.assistant[0].reasoning           # the span of its reasoning (None: none is there)

A chat is always what its template makes of its messages: ``c.add_user(t)`` has
the tokens of ``m.chat([*messages, {"role": "user", "content": t}])``. So a
template that leaves reasoning out of earlier answers does so here too.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .carry import Moved, hand_on
from .roots import Generation, Prompt, Span, short

#: Where a message says how it was arrived at, in the templates' names for it.
_REASONING = ("reasoning_content", "reasoning", "thinking")
_MARK = "\ue000{}\ue001"                                 # stands for a text while the template is tried


class Chat(Prompt):
    """A prompt from chat messages through the tokenizer's template; each message is a Span."""

    def __init__(self, model, messages: Union[str, List[Dict[str, Any]]], *, add_generation_prompt: bool = True,
                 **template_kwargs):
        """``messages``: dicts of a role and a content, or a text: one message of the user."""
        tok = model.tokenizer
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        elif isinstance(messages, dict) or not all(isinstance(m, dict) and "role" in m for m in messages):
            raise TypeError('a chat is a list of messages, [{"role": "user", "content": "Hello"}, ...], or a text, '
                            "which is one message of the user (c.add_user(text) adds another)")

        def render(ms) -> str:
            return tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=add_generation_prompt,
                                           **template_kwargs)
        text = render(messages)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        super().__init__(model, enc["input_ids"], text)
        self.chat_messages: List[Dict[str, Any]] = [dict(m) for m in messages]
        self._template, self._asks = template_kwargs, add_generation_prompt
        offsets = enc["offset_mapping"]
        #: of each message, the span of its content (None: the template left it out or rewrote it)
        self.messages: List[Optional[Span]] = []
        for m, (reasoning, content) in zip(messages, _find(text, messages, render)):
            span = None if content is None else Span.covering(offsets, *content, label=m["role"])
            why = None if reasoning is None else Span.covering(offsets, *reasoning, label=f"{m['role']} reasoning")
            if why is not None:
                if span is None:                         # it stopped before it answered
                    span = Span(why.stop, why.stop, label=m["role"])
                span.reasoning = why
            self.messages.append(span)

    def _twin(self) -> "Chat":
        q = object.__new__(Chat)
        Prompt.__init__(q, self._model, self.token_ids, self._text)
        q.chat_messages, q.messages = [dict(m) for m in self.chat_messages], list(self.messages)
        q._template, q._asks = self._template, self._asks
        return q

    def __repr__(self) -> str:
        said = [f"{m['role']}: {short(str(m.get('content') or ''))}" for m in self.chat_messages]
        return ",\n     ".join([f"Chat({self.id} @v{self.version}, {len(self)} tokens", *said]) + ")"

    # -- the messages -------------------------------------------------------------------
    def role(self, name: str) -> List[Span]:
        return [s for s, m in zip(self.messages, self.chat_messages)
                if m["role"] == name and s is not None]

    @property
    def user(self) -> List[Span]:
        return self.role("user")

    @property
    def assistant(self) -> List[Span]:
        return self.role("assistant")

    @property
    def system(self) -> List[Span]:
        return self.role("system")

    # -- the conversation goes on --------------------------------------------------------
    def add_user(self, content: str, *, add_generation_prompt: bool = True) -> "Chat":
        """A new chat: this one, then a message of the user. This one stays as
        it is. The new one has its edits, each on the tokens it was made on (an
        edit of tokens the template now leaves out goes with them;
        ``witt.GEN`` is what the new chat generates), and what is kept of the
        tokens both begin with."""
        return self._and({"role": "user", "content": content}, add_generation_prompt)

    def add_system(self, content: str, *, add_generation_prompt: bool = True) -> "Chat":
        """A new chat: this one, then a system message (see ``add_user``)."""
        return self._and({"role": "system", "content": content}, add_generation_prompt)

    def add_assistant(self, answer: Union[str, Generation], *,
                      reasoning_content: Optional[str] = None) -> "Chat":
        """A new chat: this one, then an answer (see ``add_user``): a text, or
        a generation of this chat (``c.generate(n, stop=True)``). The tokens a
        generation produced keep the edits of generated tokens
        (``witt.GEN``) it was made under. Reasoning may be part of the text,
        closed by ``</think>``, or be given apart, as the template takes it."""
        reply = answer if isinstance(answer, Generation) else None
        message = {"role": "assistant", "content": answer if reply is None else reply.text}
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content
        return self._and(message, False, reply)

    def add(self, message: Dict[str, Any], *, add_generation_prompt: Optional[bool] = None) -> "Chat":
        """A new chat: this one, then any message the template knows, as in
        ``m.chat([...])`` (a tool's result, an answer that calls tools)."""
        asks = message["role"] != "assistant" if add_generation_prompt is None else add_generation_prompt
        return self._and(dict(message), asks)

    def _and(self, message: Dict[str, Any], asks: bool, reply: Optional[Generation] = None) -> "Chat":
        template = {k: v for k, v in self._template.items() if k != "continue_final_message"}
        q = Chat(self._model, [*self.chat_messages, message], add_generation_prompt=asks, **template)
        hand_on(self, q, self._moved(q, reply if reply is not None and reply.prompt is self else None))
        return q

    def _moved(self, q: "Chat", reply: Optional[Generation]) -> Moved:
        """Where this chat's tokens (and its reply's) are in ``q``, which says
        the same and one message more."""
        n, b = len(self), q._ir_prompt.input_ids
        produced = [] if reply is None else reply.token_ids
        a = self._ir_prompt.input_ids + produced
        shared = _alike(a, b)
        mine, theirs = list(self.messages), q.messages[:len(self.messages)]
        said, start, stop = q.messages[-1], n, shared
        if reply is not None and said is not None:
            if any(name in q.chat_messages[-1] for name in _REASONING):
                start = said.start                       # reasoning somebody wrote: not generated
            elif shared <= n:                            # the template says something before the answer
                start = (said.reasoning or said).start
            stop = max(shared, said.stop)
            if stop == said.stop and b[stop:stop + 1] == produced[-1:]:
                stop += 1                                # the token it ended with
            mine.append(Span(n, len(a)))
            theirs.append(Span(start, stop))
        # Equal tokens of different parts of a chat are not the same ones: the
        # template's <think> and one that a message begins with, the
        # <|im_start|> of an invitation to answer and of the message now there.
        shared = min([shared, *(x.start for s, t in zip(_parts(mine), _parts(theirs))
                                if getattr(s, "start", None) != getattr(t, "start", None)
                                for x in (s, t) if x is not None)])
        asked = (self._invites(), n) if self._asks and q._asks else None
        if asked is not None:
            shared = min(shared, asked[0])
        places = _places(a, b, shared, mine, theirs, asked)
        if reply is None:
            return Moved(shared, places)
        return Moved(shared, places, reply=(start, stop) if start < stop else None,
                     run=(reply.version, None if reply.latent else reply.run.id), ended=True)

    def _invites(self) -> int:
        """The token at which the template's invitation to answer begins."""
        tok = self._model.tokenizer
        text = tok.apply_chat_template(self.chat_messages, tokenize=False, add_generation_prompt=False,
                                       **self._template)
        return _alike(self._ir_prompt.input_ids, tok(text, add_special_tokens=False)["input_ids"])


# ---------------------------------------------------------------------------
# Where a message is in the rendered text
# ---------------------------------------------------------------------------

Range = Optional[Tuple[int, int]]


def _said(m: Dict[str, Any]) -> Tuple[str, str, Optional[str]]:
    """What a message says: (its reasoning, its content, the name the reasoning
    is given under: None when it is part of the content, closed by ``</think>``)."""
    content = m.get("content")
    content = content if isinstance(content, str) else ""
    for name in _REASONING:
        if isinstance(m.get(name), str):
            return m[name], content, name
    if m["role"] == "assistant" and "</think>" in content:
        before, _, after = content.rpartition("</think>")
        return before.rpartition("<think>")[2], after, None
    return "", content, None


def _find(text: str, messages: Sequence[Dict[str, Any]], render: Callable) -> List[Tuple[Range, Range]]:
    """Of each message, the characters of its reasoning and of its content in
    the rendered ``text``. The template is run once more with a mark in the
    place of each: what stands between the marks is the template's own, so a
    message is not mistaken for a part of it (nor for a part of another)."""
    said = [_said(m) for m in messages]
    marked = []
    for i, (m, (reasoning, content, name)) in enumerate(zip(messages, said)):
        why = _MARK.format(2 * i) if reasoning.strip() else reasoning
        what = _MARK.format(2 * i + 1) if content.strip() else content
        if name is not None:
            m = {**m, name: why, "content": what if isinstance(m.get("content"), str) else m.get("content")}
        elif isinstance(m.get("content"), str) and content != m["content"]:   # reasoning inside the content
            opened = "<think>" in m["content"]
            m = {**m, "content": ("<think>\n" if opened else "") + f"{why}\n</think>\n\n{what}"}
        elif content:
            m = {**m, "content": what}
        marked.append(m)
    texts = {str(2 * i + k): s for i, pair in enumerate(said) for k, s in enumerate(pair[:2])}
    found = _between(text, re.split(_MARK.format(r"(\d+)"), render(marked)), texts)
    if found is None:                                    # what it writes depends on what is said
        found = _one_by_one(text, texts)
    return [(found.get(str(2 * i)), found.get(str(2 * i + 1))) for i in range(len(messages))]


def _between(text: str, pieces: List[str], texts: Dict[str, str]) -> Optional[Dict[str, Tuple[int, int]]]:
    """The place of each text, from the template's own text around the marks
    (``pieces``: own, mark, own, mark, ..., own). None if that is not how ``text`` reads."""
    if not text.startswith(pieces[0]):
        return None
    found, at = {}, len(pieces[0])
    for mark, own in zip(pieces[1::2], pieces[2::2]):
        said = next((s for s in _spelled(texts[mark]) if text.startswith(s + own, at)), None)
        if said is None:
            return None
        found.setdefault(mark, (at, at + len(said)))
        at += len(said) + len(own)
    return found if at == len(text) else None


def _spelled(s: str) -> List[str]:
    """How a template may write a text: as it is, or without the blanks around it."""
    return sorted({s, s.strip(), s.strip("\n"), s.lstrip("\n"), s.rstrip()}, key=len, reverse=True)


def _one_by_one(text: str, texts: Dict[str, str]) -> Dict[str, Tuple[int, int]]:
    """The place of each text, searched for in order."""
    found, cursor = {}, 0
    for mark, said in texts.items():
        for s in _spelled(said):
            at = text.find(s, cursor) if s.strip() else -1
            if at >= 0:
                found[mark] = (at, at + len(s))
                cursor = at + len(s)
                break
    return found


# ---------------------------------------------------------------------------
# Where a chat's tokens are in the next one
# ---------------------------------------------------------------------------

def _alike(a: List[int], b: List[int]) -> int:
    """How many tokens both begin with."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _parts(messages: Sequence[Optional[Span]]) -> List[Optional[Span]]:
    """The reasoning and the content of each message."""
    return [s for m in messages for s in ((None, None) if m is None else (m.reasoning, m))]


def _places(a: List[int], b: List[int], shared: int, mine: Sequence[Optional[Span]],
            theirs: Sequence[Optional[Span]], asked: Optional[Tuple[int, int]]) -> List[Optional[int]]:
    """The place in ``b`` of each token of ``a``, the first ``shared`` being the
    same: a message's tokens where that message is, the markers next to it with
    it. ``asked``: both end in the template's invitation to answer, which in
    ``a`` is these tokens (first, end); it goes to the end of ``b``."""
    at: List[Optional[int]] = [i if i < shared else None for i in range(len(a))]
    taken = set()

    def put(i: int, j: int) -> bool:
        if min(i, j) < shared or at[i] is not None or j in taken or a[i] != b[j]:
            return False
        at[i] = j
        taken.add(j)
        return True

    if asked is not None:                                # first: no message's markers reach into it
        for i, j in zip(reversed(range(*asked)), reversed(range(len(b)))):
            if not put(i, j):
                break
    here, there = _parts(mine), _parts(theirs)
    in_a = {i for s in here if s is not None for i in range(s.start, s.stop)}
    in_b = {j for s in there if s is not None for j in range(s.start, s.stop)}
    pairs = [(s, t) for s, t in zip(here, there) if s is not None and t is not None]
    for s, t in pairs:                                   # what is said: from its start, and from its end
        n, k = min(len(s), len(t)), 0
        while k < n and a[s.start + k] == b[t.start + k]:
            put(s.start + k, t.start + k)
            k += 1
        for r in range(1, n - k + 1):
            if a[s.stop - r] != b[t.stop - r]:
                break
            put(s.stop - r, t.stop - r)

    def along(i: int, j: int, by: int) -> None:          # the markers next to it
        while 0 <= i < len(a) and 0 <= j < len(b) and i not in in_a and j not in in_b and put(i, j):
            i, j = i + by, j + by

    for s, t in pairs:
        along(s.stop, t.stop, 1)
        along(s.start - 1, t.start - 1, -1)
    return at
