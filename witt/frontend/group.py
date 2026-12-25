"""
Prompt groups: a leading member axis above the prompt.

    g = m.prompts(["The capital of France is", "The capital of Italy is"])
    g[:][-1][10].resid_post               # (2, d): every member's last token, stacked
    g[:][witt.ALL][10].resid_post += v    # one edit per member (the value broadcast)
    g[:][-1][10].resid_post = rows        # (2, d): member i gets row i
    g[0]                                  # one member: a prompt

A read stacks the members' values and needs them to agree in shape: a token
selection that would be ragged across members is an error to read, never
padding (design record §2), though it can still be edited. Reductions run per
member where the activation lives, then stack (``pushdown``). Members keep
their own patch lists and versions.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from ..core.sites import MODULES
from .address import group, stacked
from .roots import Generation, Prompt
from .ref import ActivationRef

#: How many of its prompts a group shows.
SHOWN = 8


class _Members(ActivationRef):
    """A ref above the roots: its first axis is the members of a group. An int
    gives one member (a root); a slice or a list, the address of those members."""

    depth = -1
    _items: list

    def _bind(self, key) -> ActivationRef:
        if isinstance(key, int) and not isinstance(key, bool):
            return self._items[key]
        if isinstance(key, str):
            raise TypeError(f"say first which prompts of the group: g[:][{key!r}] is of all of them, "
                            f"g[0][{key!r}] of the first" if key not in MODULES else
                            f"{key} is a hidden state of a token at a layer: g[:][token][layer].{key} "
                            f"is that of every prompt of the group")
        chosen = self._items[key] if isinstance(key, slice) else [self._items[i] for i in key]
        if not chosen:
            raise IndexError("the selection names no member of the group")
        return group(list(chosen))

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)


class PromptGroup(_Members):
    """Prompts with a leading member axis: ``g[:]`` addresses every member."""

    def __init__(self, prompts: Sequence[Prompt]):
        self.prompts: List[Prompt] = list(prompts)
        if not self.prompts:
            raise ValueError("an empty prompt group")
        self._items, self._model = self.prompts, self.prompts[0]._model

    def clone(self) -> "PromptGroup":
        """A branch of every member (``Prompt.clone``)."""
        return PromptGroup([p.clone() for p in self.prompts])

    def generate(self, max_new_tokens: int = 32, *, temperature: float = 0.0, top_p: float = 1.0,
                 top_k: int = 0, seed: Optional[int] = None, stop=None, latent: int = 0,
                 latent_from=None) -> "GroupGeneration":
        """One generation per member, sampled in one batched plan. With ``stop``
        (``Prompt.generate``) each ends where it ends: their lengths may differ."""
        return GroupGeneration([p.generate(max_new_tokens, temperature=temperature, top_p=top_p,
                                           top_k=top_k, seed=seed, stop=stop, latent=latent,
                                           latent_from=latent_from)
                                for p in self.prompts])

    def logprob(self) -> ActivationRef:
        """(members, tokens − 1): each member's ``Prompt.logprob()``, stacked
        (members of different lengths cannot be: take each member's)."""
        return stacked([p.logprob() for p in self.prompts])

    def __repr__(self) -> str:
        shown = [repr(p) for p in self.prompts[:SHOWN]]
        if len(self) > SHOWN:
            shown.append(f"... and {len(self) - SHOWN} more")
        return "PromptGroup([" + ",\n             ".join(shown) + "])"


class GroupGeneration(_Members):
    """Generations of a PromptGroup's members, sampled in one batched plan."""

    def __init__(self, gens: List[Generation]):
        self.generations = gens
        self._items, self._model = gens, gens[0]._model

    @property
    def token_ids(self) -> List[List[int]]:
        """Every member's sample, generated in one batched plan."""
        new = [g for g in self.generations if g._ids is None]
        for g, ids in zip(new, self._model.compute(new) if new else ()):
            g._sampled(ids.tolist())
        return [g.token_ids for g in self.generations]

    def _bind(self, key):
        """Naming their positions takes their lengths: those that may stop early
        are sampled first, together."""
        if any(g._count is None for g in self.generations):
            self.token_ids
        return _Members._bind(self, key)

    @property
    def texts(self) -> List[str]:
        self.token_ids                                   # sample them together
        return [g.text for g in self.generations]

    def logprob(self, through_thoughts: bool = False) -> ActivationRef:
        """(members, tokens) teacher-forced log-probabilities."""
        if any(g._count is None for g in self.generations):
            self.token_ids                                   # sample them together
        return stacked([g.logprob(through_thoughts) for g in self.generations])

    def __repr__(self) -> str:
        """Shown, they are their texts: looking at them runs them."""
        if self._model._busy:
            return f"GroupGeneration({len(self)} generations, running)"
        return "GroupGeneration([" + ",\n                 ".join(map(repr, self.texts)) + "])"
