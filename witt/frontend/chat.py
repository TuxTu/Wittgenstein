"""
Chats: a prompt rendered by the model's chat template, with message spans.

    c = m.chat([{"role": "user", "content": "Is Canberra the capital?"}])
    c.user[0]                          # Span of the first user message's content
    c[c.user[0]][10].resid_post        # every token of it, layer 10
    c[c.user[0][-1]][10].resid_post    # its last token

A span binds the token axis (strict left-to-right addressing); selecting within
a span is ``span[i]`` / ``span[a:b]``, before binding (design record §6).
Spans are found from the template's character offsets, so they cover exactly the
message content, not the role markers around it.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .roots import Prompt, Span


class Chat(Prompt):
    """A prompt from chat messages through the tokenizer's template; each message is a Span."""

    def __init__(self, model, messages: List[Dict[str, str]], *, add_generation_prompt: bool = True,
                 **template_kwargs):
        tok = model.tokenizer
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=add_generation_prompt, **template_kwargs)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        super().__init__(model, enc["input_ids"], text)
        self.chat_messages = [dict(m) for m in messages]
        offsets = enc["offset_mapping"]
        self.messages: List[Optional[Span]] = []
        cursor = 0
        for m in messages:
            content = m.get("content") or ""
            at = text.find(content, cursor) if content else -1
            if at < 0:
                self.messages.append(None)          # the template rewrote this content
                continue
            end = at + len(content)
            self.messages.append(Span.covering(offsets, at, end, label=m["role"]))
            cursor = end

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
