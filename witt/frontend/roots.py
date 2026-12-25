"""
Roots: the refs of depth 0, which own what the hierarchy below them views. A
prompt (its tokens and its patch list), a generation (a sample from a prompt
version), a replay (a prompt continuing a generation); and the token
selections only a root can resolve: ``witt.GEN``, ``witt.ALL``, and spans.

    p = m.prompt("The Eiffel Tower is in the city of")
    p[-1][20].resid_post += v            # an edit: the prompt is now at version 1
    g = p.generate(16)                   # a sample from version 1
    print(g.text)                        # looking at it runs it
    g[:][20].resid_post                  # activations at the generated positions
    q = p.clone()                        # a branch: p's tokens and edits so far
    q = p.step()                         # p and its next token, with p's edits
"""
from __future__ import annotations

import dataclasses
import itertools
import operator
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .. import edits, ir
from ..compile import token_positions
from ..core.sites import LAST_LAYER_MODULES, MODULES, check_site
from ..errors import SiteError
from . import words
from .address import Location, address_at, value_for
from .carry import Moved, hand_on
from .ref import ActivationRef

_ids = itertools.count()          # prompts: p0, p1, ...
_gen_ids = itertools.count()      # generations: g0, g1, ...


class _Marker:
    """Symbolic token selections: every generated position, every position."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"witt.{self.name}"


GEN = _Marker("GEN")      # positions after the prompt: what a generation produces
ALL = _Marker("ALL")      # prompt and generated positions


class Span:
    """A run of tokens of a prompt (e.g. a chat message). As a token selector it
    binds the token axis; ``span[i]`` / ``span[a:b]`` select within it.
    ``reasoning``: of an answer in a chat, the span of the reasoning before it."""

    __slots__ = ("start", "stop", "scalar", "label", "reasoning")

    def __init__(self, start: int, stop: int, scalar: bool = False, label: str = ""):
        self.start, self.stop, self.scalar, self.label = start, stop, scalar, label
        self.reasoning: Optional[Span] = None

    def __len__(self) -> int:
        return self.stop - self.start

    def __getitem__(self, key) -> "Span":
        n = len(self)
        if isinstance(key, int):
            i = key + n if key < 0 else key
            if not 0 <= i < n:
                raise IndexError(f"token {key} out of a {n}-token span")
            return Span(self.start + i, self.start + i + 1, True, self.label)
        if isinstance(key, slice):
            a, b, step = key.indices(n)
            if step != 1:
                raise ValueError("stepped slices are not supported")
            return Span(self.start + a, self.start + max(a, b), False, self.label)
        raise TypeError(f"cannot select within a span with {type(key).__name__}")

    @classmethod
    def covering(cls, offsets: Sequence[Tuple[int, int]], start: int, stop: int,
                 label: str = "", first: int = 0) -> Optional["Span"]:
        """The tokens covering characters [start, stop) of a text, from the
        tokenizer's character offsets (one (start, stop) per token; the first
        token is the prompt's token ``first``): every token that overlaps the
        range, whole. None when no token does."""
        toks = [i for i, (a, b) in enumerate(offsets) if a < stop and b > start]
        return cls(first + toks[0], first + toks[-1] + 1, label=label) if toks else None

    def selector(self) -> ir.Sel:
        return ir.Index(self.start) if self.scalar else ir.Slice(self.start, self.stop)

    def __repr__(self) -> str:
        what = f"{self.start}" if self.scalar else f"{self.start}:{self.stop}"
        return f"Span({self.label + ' ' if self.label else ''}{what})"


def short(text: str) -> str:
    """A text as it is shown on a line: of a long one, its start."""
    return repr(text if len(text) <= 40 else text[:37] + "...")


# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------

class Root(ActivationRef):
    """The ref of depth 0: a prompt or a generation. ``root[tokens]`` starts an
    address (``root[tokens][layers].module``), a snapshot of the root as it is."""

    _model: Any
    _ir_prompt: ir.Prompt
    _run_id: Optional[str] = None
    _spelled: Optional[words.Spelled] = None       # its tokens as text, once asked for
    depth = 0

    def _bind(self, key) -> ActivationRef:
        """Binds tokens: the first narrowing takes the version."""
        if isinstance(key, str) and key in MODULES and not words.find(self._spelling(), key):
            layer = "" if key in LAST_LAYER_MODULES else "[5]"
            raise SiteError(f"{key} is a hidden state of a token at a layer: name these first, "
                            f"p[token][layer].{key}, as in p[-1]{layer}.{key}")
        return address_at(Location(self, self._snapshot(), self._token_selector(key)))

    # -- its tokens as text --------------------------------------------------------------
    def _spelling(self) -> words.Spelled:
        if self._spelled is None:
            self._spelled = words.spell(self._model.tokenizer, self.token_ids)
        return self._spelled

    @property
    def tokens(self) -> List[str]:
        """Each token as text (the space before a word is part of its token)."""
        return list(self._spelling().pieces)

    def _said(self, tokens: ir.Sel, first: int = 0) -> str:
        """The tokens of an address as the text they are, to show with it: empty
        when they are still to come. ``first``: the position of its first token."""
        pos = token_positions(tokens, len(self))
        if pos.last is None or not first <= pos.first <= pos.last < first + len(self.token_ids):
            return ""
        pieces = self._spelling().pieces
        if not pos.is_explicit:
            return short("".join(pieces[pos.start - first:pos.stop - first]))
        said = [repr(pieces[t - first]) for t in pos.items.tolist()]
        return ", ".join(said[:6]) + (", ..." if len(said) > 6 else "")

    def find(self, text: str, occurrence: Optional[int] = None) -> Span:
        """The tokens that some words of the text are, as a span:
        ``p.find("Eiffel Tower")``, of which ``[-1]`` is the last and ``len()``
        how many they are. ``p["Eiffel Tower"]`` names them in an address.
        Whole words are preferred ("is" is not found in "This" when it is there
        by itself), and a token partly in the words is taken whole. Words that
        are there more than once are refused, unless ``occurrence`` says which:
        counted from 0, or, negative, from the last."""
        if not isinstance(text, str):
            raise TypeError(f"find takes a piece of the text, not {type(text).__name__}")
        runs = words.find(self._spelling(), text)
        if not runs:
            raise words.not_there(text, self._spelling().text)
        if occurrence is None:
            if len(runs) > 1:
                raise words.several(text, runs)
            occurrence = 0
        elif not -len(runs) <= occurrence < len(runs):
            raise SiteError(f"{text!r} is in this text {len(runs)} times: there is no occurrence "
                            f"{occurrence} (they count from 0)")
        return Span(*runs[occurrence], label=text)

    def __iter__(self):
        """Token by token: each an address with that token bound."""
        return iter([self[i] for i in range(len(self))])

    def _check_module(self, module: str, layers) -> str:
        spec = self._model.spec
        for layer in ir.resolve_layers(layers, spec.n_layers):
            check_site(spec, layer, module)           # SiteError: also a KeyError
        return module

    def _token_count(self, s: ir.Sel):
        """Positions a read of the selection has: None for one (no axis); "unknown"
        for positions only a generation of the prompt will produce."""
        if isinstance(s, ir.Index):
            return None
        if isinstance(s, ir.Slice):
            if s.stop is not None:
                return s.stop - s.start
            return "unknown" if s.start >= len(self) else len(self) - s.start
        return len(s.items)


class Prompt(Root):
    """A tokenized input and the edits made to its run: the root of its hidden
    states' addresses."""

    def __init__(self, model, token_ids: List[int], text: Optional[str] = None):
        """``token_ids``: a list of ints, owned by the prompt from now on
        (``Model.prompt`` checks what a caller passes)."""
        self._model = model
        self._ir_prompt = ir.Prompt(f"p{next(_ids)}", token_ids)
        self._text = text
        self._keep: List[Any] = []          # values its patches read keep their prompts alive
        model._register(self)

    # -- identity and state ----------------------------------------------------
    @property
    def id(self) -> str:
        return self._ir_prompt.id

    @property
    def token_ids(self) -> List[int]:
        return list(self._ir_prompt.input_ids)

    @property
    def text(self) -> str:
        if self._text is None:
            self._text = self._model.tokenizer.decode(self.token_ids)
        return self._text

    @property
    def version(self) -> int:
        """The number of edits made so far."""
        return self._ir_prompt.version

    def __len__(self) -> int:
        return len(self._ir_prompt.input_ids)

    @property
    def edits(self) -> tuple:
        """Every edit made to this prompt, as written, in order: the records
        on its sheet (``witt.sheet``). ``p[t][l].module.edits`` are those that
        wrote that activation."""
        from ..sheet import sheet_of
        return sheet_of(self._ir_prompt).describe(said=self._said)

    def clone(self) -> "Prompt":
        """A new prompt with this one's tokens and its edits so far: a branch to
        edit further without touching this one (a sweep's variants, a
        corrupted run to patch into). Edit values keep reading what they read.
        The clone does not hold this prompt: a search that goes on from the
        newest clone keeps that one alone."""
        q = self._twin()
        q._spelled = self._spelled
        hand_on(self, q)                          # its edits, and what is kept: the same vectors
        return q

    def _twin(self) -> "Prompt":
        """A prompt of the same tokens, without the edits."""
        return Prompt(self._model, self.token_ids, self._text)

    def _snapshot(self) -> int:
        return self.version

    def _label(self) -> str:
        return self.id

    # -- addressing hooks (used by Address and Location) -----------------------------
    def _token_selector(self, key) -> ir.Sel:
        if key is GEN:
            return ir.Slice(len(self), None)
        if key is ALL:
            return ir.Slice(0, None)
        if isinstance(key, str):
            key = self.find(key)
        if isinstance(key, Span):
            return key.selector()
        if isinstance(key, slice):
            a, b, step = key.indices(len(self))
            if step != 1:
                raise ValueError("stepped slices are not supported")
            return ir.Slice(a, max(a, b))
        s = ir.sel(key)
        n = len(self)
        first = s.i if isinstance(s, ir.Index) else min(s.items) if isinstance(s, ir.Items) and s.items else 0
        if first < -n:
            raise IndexError(f"token {first} is before the start of a {n}-token prompt")
        if isinstance(s, ir.Items):                  # [0, -n] name one token twice
            at = [i + n if i < 0 else i for i in s.items]
            twice = next((i for i in at if at.count(i) > 1), None)
            if twice is not None:
                raise ValueError(f"tokens {list(s.items)} name token {twice} twice in a "
                                 f"{n}-token prompt; select each once")
        return s

    def _key_count(self) -> int:
        """Key positions the prompt's run computes (an attention pattern's width per head)."""
        return len(self)

    def _token_count(self, s: ir.Sel):
        """As a root's; a token past the prompt's end is one a generation will
        produce: it can be edited (steering that position), not read here."""
        n = len(self)
        if isinstance(s, ir.Index) and s.i >= n:
            return "unknown"
        if isinstance(s, ir.Items) and any(i >= n for i in s.items):
            return "unknown"
        return Root._token_count(self, s)

    def _positions(self, s: ir.Sel) -> List[int]:
        """The prompt positions a selection names (generated ones are not known yet)."""
        n = len(self)
        if isinstance(s, ir.Index):
            return [s.i + n if s.i < 0 else s.i]
        if isinstance(s, ir.Slice):
            return list(range(s.start, n if s.stop is None else min(s.stop, n)))
        return [i + n if i < 0 else i for i in s.items]

    def _patch(self, loc: Location, op: str, value, scale: float) -> ir.Patch:
        """One edit at a location, checked: ``address.write`` records it."""
        problem = edits.site_problem(loc.module, op, loc.cols)
        if problem:
            raise TypeError(problem)
        v, lazy = value_for(loc, op, value)
        if lazy is not None:
            if lazy._model is not self._model:
                raise ValueError("values from two different models cannot be combined")
            self._keep.append(lazy)
        return ir.Patch(loc.region(), op, v, scale)

    # -- inference -------------------------------------------------------------------
    def generate(self, max_new_tokens: int = 32, *, temperature: float = 0.0, top_p: float = 1.0,
                 top_k: int = 0, seed: Optional[int] = None, stop=None, latent: int = 0,
                 latent_from=None) -> "Generation":
        """A generation from the prompt as it is now, edits included: exactly
        ``max_new_tokens`` tokens (it does not stop at an end-of-sequence token;
        ``.text`` does), or with ``stop`` at most that many. ``stop=True``: it
        ends at the model's end-of-sequence tokens (``m.eos_ids``);
        ``stop="</think>"``, a token id or a list of them: at these too. The
        token it ends at is its last. Greedy at temperature 0. ``seed``: sample
        with a generator of this seed, so the same seed gives the same sample
        from the same distribution (compare a steered and an unsteered run
        under the same noise). It runs when it is looked at (``.text``,
        ``.token_ids``) or computed with other values (``witt.compute``); one
        that may stop early, also when its length is asked for or one of its
        positions is named, since how many there are is known only then."""
        return Generation(self, max_new_tokens, temperature, top_p, top_k, latent, latent_from,
                          seed=seed, stop=stop)

    def step(self, n: int = 1, *, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0,
             seed: Optional[int] = None) -> "Prompt":
        """This prompt and its next token (or the next ``n``), generated under
        its edits: a new prompt, this one stays as it is. It has the edits of
        this one, and what is kept of its tokens. So ``p.step().step()`` ends in
        the two tokens of ``p.generate(2)``, and each token can be looked at,
        and edits added, before the next. (Each step is a run over the prompt:
        for many tokens at once, ``generate``.)"""
        ids = self.generate(n, temperature=temperature, top_p=top_p, top_k=top_k, seed=seed).token_ids
        old, end = len(self), len(self) + len(ids)
        q = Prompt(self._model, self.token_ids + ids)
        hand_on(self, q, Moved(old, range(end), reply=(old, end), run=(self.version, "")))
        return q

    def logprob(self) -> ActivationRef:
        """The log-probability of each token after the first, given the tokens
        before it: (len(prompt) − 1,). Differentiable in any edit value that
        requires grad."""
        return self[:-1].logits.next_logprob()

    def __repr__(self) -> str:
        return f"Prompt({self.id} @v{self.version}, {len(self)} tokens: {short(self.text)})"


class Generation(Root):
    """A sample from a prompt version: tokens, and the activations that
    produced them. Its token axis is the generated positions whose activations
    are computed (all but the last token, which is never fed back). How many
    tokens it has is known from the start, unless it may ``stop`` before
    ``max_new_tokens``: then it is run to know."""

    def __init__(self, prompt: Prompt, max_new_tokens: int, temperature: float,
                 top_p: float = 1.0, top_k: int = 0, latent: int = 0, latent_from=None,
                 seed: Optional[int] = None, stop=None):
        """``latent=k``: the first k generated inputs are not the sampled tokens'
        embeddings but the model's own state one position back (continuous
        thoughts), from ``latent_from`` = (layer, module), by default the final
        norm's output, what the LM head sees. Those k sampled tokens are
        placeholders: ``logprob()[k:]`` scores the language that follows."""
        try:
            max_new_tokens = operator.index(max_new_tokens)          # 8.0 is no count of tokens
        except TypeError:
            raise TypeError(f"how many tokens to generate is a whole number, as in p.generate(10), "
                            f"not {max_new_tokens!r}") from None
        if max_new_tokens < 1:
            raise ValueError("a generation produces at least one token")
        self.prompt, self.max_new_tokens = prompt, max_new_tokens
        self.sampling = ir.Sampling(temperature, top_p, top_k, seed)   # checked here
        self._model = prompt._model
        self._ir_prompt = prompt._ir_prompt
        self.version = prompt.version
        self._run_id = f"g{next(_gen_ids)}"
        if not 0 <= latent < max_new_tokens:
            raise ValueError(f"latent steps run over generated inputs: 0 <= latent < "
                             f"max_new_tokens ({max_new_tokens}), not {latent}")
        spec = prompt._model.spec
        source = (spec.n_layers - 1, "final_norm") if latent_from is None else tuple(latent_from)
        if latent and spec.feature_dim(source[1]) != spec.hidden_size:
            raise ValueError(f"latent states come from a hidden-size site, not {source[1]}")
        ends = _stop_ids(self._model, stop)
        if latent and ends:
            raise ValueError("latent steps feed states, not tokens: such a generation has a fixed "
                             "number of tokens (no stop)")
        self.latent = latent
        self.run = ir.Run(prompt.id, self.version, max_new_tokens, id=self._run_id,
                          sampling=self.sampling, stop=ends, latent=latent,
                          latent_from=source if latent else None)
        self._count: Optional[int] = None if ends else max_new_tokens      # tokens (None: not known yet)
        self._ids: Optional[List[int]] = None                              # ... themselves, once sampled
        self._model._register_run(self)
        self._replay: Dict[bool, Any] = {}
        _warn_out_of_reach(prompt, len(prompt) + max_new_tokens - 1)

    @property
    def _tokens(self) -> int:
        """How many tokens it has."""
        return len(self.token_ids) if self._count is None else self._count

    def _snapshot(self) -> int:
        return self.version

    def _label(self) -> str:
        return f"{self.prompt.id}#{self._run_id}"

    @property
    def edits(self) -> tuple:
        """The edits of its prompt that this generation was sampled under."""
        from ..sheet import sheet_of
        return sheet_of(self._ir_prompt).describe(version=self.version, said=self.prompt._said)

    # -- the sample ------------------------------------------------------------------
    @property
    def token_ids(self) -> List[int]:
        """The sampled tokens: all ``max_new_tokens`` of them, or up to the one
        it stopped at. Sampled once, then fixed."""
        if self._ids is None:
            self._sampled(self._model._outputs(self))
        return list(self._ids)

    def _sampled(self, ids: List[int]) -> None:
        self._ids, self._count = ids, len(ids)

    @property
    def text(self) -> str:
        """The sample as text, up to its first end-of-sequence token."""
        ids = self.token_ids
        cut = next((i for i, t in enumerate(ids) if t in self._model.eos_ids), len(ids))
        return self._model.tokenizer.decode(ids[:cut])

    def __str__(self) -> str:
        return self.text

    def _said(self, tokens: ir.Sel, first: int = 0) -> str:
        return "" if self._ids is None else Root._said(self, tokens, len(self.prompt))     # showing runs nothing

    # -- addressing hooks ----------------------------------------------------------
    def __len__(self) -> int:
        return self._tokens - 1                        # computed generated positions

    def _key_count(self) -> int:
        return len(self.prompt) + self._tokens - 1

    def _token_selector(self, key) -> ir.Sel:
        """The same selectors as a prompt's (``ir.sel``), over the generated
        positions whose activations exist: g[0] is the first generated token."""
        if isinstance(key, str):
            key = self.find(key)
        n, P = len(self), len(self.prompt)
        if isinstance(key, Span):
            if key.stop > n:
                raise SiteError(f"{key.label!r} ends in the last token this generation made, which the "
                                f"model never read: it has no hidden states. Generate one token more")
            key = key.selector()
        s = ir.sel(key)

        def at(i: int) -> int:
            j = i + n if i < 0 else i
            if j == n:
                raise IndexError(f"generated token {i} is the last one made, which the model never read: it "
                                 f"has no hidden states. Generate one token more")
            if not 0 <= j < n:
                raise IndexError(f"generated token {i} out of the {n} whose activations exist")
            return P + j

        if isinstance(s, ir.Index):
            return ir.Index(at(s.i))
        if isinstance(s, ir.Slice):
            a, b, _ = slice(s.start, s.stop).indices(n)
            return ir.Slice(P + a, P + max(a, b))
        return ir.Items([at(i) for i in s.items])

    def _positions(self, s: ir.Sel) -> List[int]:
        if isinstance(s, ir.Index):
            return [s.i]
        if isinstance(s, ir.Slice):
            return list(range(s.start, s.stop))
        return list(s.items)

    def _patch(self, loc, op, value, scale):
        raise TypeError("a generation is a sample, not editable: edit its prompt "
                        "(e.g. prompt[witt.GEN]) before generating")

    # -- replay ------------------------------------------------------------------------
    def logprob(self, through_thoughts: bool = False) -> ActivationRef:
        """Teacher-forced log-probability of each generated token under the
        prompt's edits as of this generation: (tokens,). Differentiable in any
        edit value that requires grad.

        A latent generation's fed states are replayed as recorded constants, so
        gradients stop at each feedback edge; ``through_thoughts=True``
        recomputes them in sequence on the torch backend and backpropagates
        along the chain of thoughts too (one forward per thought)."""
        chained = bool(through_thoughts and self.latent)
        P, n = len(self.prompt), self._tokens
        if self._replay.get(chained) is None:
            p = ir.Prompt(f"{self.prompt.id}~{self._run_id}{'~chain' if chained else ''}",
                          self.prompt._ir_prompt.input_ids, list(self._ir_prompt.patches[:self.version]),
                          extends=dataclasses.replace(self.run, max_new_tokens=n), through_latent=chained)
            self._replay[chained] = _Replay(self._model, p, keep=[self, *self.prompt._keep])
        return self._replay[chained][P - 1:P - 1 + n][-1].logits.next_logprob()

    def __repr__(self) -> str:
        """Shown, it is its text: looking at it runs it."""
        if self._model._busy:                          # (in a monitor's callback nothing can run)
            return f"Generation({self._label()} @v{self.version}, running)"
        return f"Generation({self._label()} @v{self.version}, {self._tokens} tokens: {self.text!r})"


def _warn_out_of_reach(prompt: Prompt, end: int) -> None:
    """An edit of single tokens past the last one a generation's run computes
    (``end``) does nothing there: say so."""
    for i, patch in enumerate(prompt._ir_prompt.patches):
        s = patch.region.tokens
        first = s.i if isinstance(s, ir.Index) else min(s.items) if isinstance(s, ir.Items) and s.items else 0
        if first >= end:
            warnings.warn(f"{prompt.edits[i]!r} changes nothing here: the prompt has {len(prompt)} tokens, "
                          f"and this generation's run ends at token {end - 1}", stacklevel=4)


def _stop_ids(model, stop) -> Tuple[int, ...]:
    """The tokens a generation ends at: none, or the model's end-of-sequence
    tokens (``stop=True``) and those named (ids, or texts of one token each)."""
    if stop is None or stop is False:
        return ()
    named = [] if stop is True else [stop] if isinstance(stop, (int, str)) else list(stop)
    ids = set(model.eos_ids)
    for t in named:
        ids.add(model.token(t) if isinstance(t, str) else operator.index(t))
    if not ids:
        raise ValueError("the model names no end-of-sequence token: say which tokens end the "
                         "generation, stop=[...]")
    return tuple(sorted(ids))


class _Replay(Prompt):
    """A prompt continuing a generation: its tokens and the generation's."""

    def __init__(self, model, ir_prompt: ir.Prompt, keep=()):
        self._model = model
        self._ir_prompt = ir_prompt
        self._text = ""
        self._keep = list(keep)
        model._register(self)

    def __len__(self) -> int:
        return len(self._ir_prompt)

    def _patch(self, loc, op, value, scale):
        raise TypeError("a replay is read-only")
