"""
The model: tokenizer, site vocabulary, and the executor that runs everything
compiled from the front end.

    m = witt.load("Qwen/Qwen3-8B", engine="sglang")   # or "vllm", or "torch"
    p = m.prompt("The Eiffel Tower is in")
    h = p[-1][20].resid_post                          # a tensor: nothing runs
    h.norm()                                          # looking at it: one plan, batched backend calls

A model is given its backends (``witt.load`` opens them: ``witt/loading.py``):
one that runs forward passes and generation, and one that computes gradients.
Nothing in the front end builds or names a backend.
"""
from __future__ import annotations

import contextvars
import operator
import os
import sys
import threading
import warnings
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Union

import torch

from .. import ir
from ..core.sites import ModelSpec
from ..errors import SiteError
from ..execute import Executor
from .address import locations, missing
from .ref import ActivationRef

if TYPE_CHECKING:
    from ..backends.base import Backend
    from .chat import Chat
    from .group import PromptGroup
    from .roots import Prompt

#: Set in a thread while it runs a monitor's callback: the model is busy there.
DELIVERING = threading.local()

#: What a loop is told that has run the model many times, once a look (``Model._looked``).
LOOKS = 10
TOGETHER = {
    "value": ("this line has run the model {n} times, for one value each time. Values that do not "
              "depend on each other need one run: collect them in a list, then witt.compute(the_list)"),
    "generation": ("this line has run the model {n} times, for one generation each time. Generations that "
                   "do not depend on each other run together: m.prompts([text, text, ...]).generate(n).texts"),
}

#: What is looked for on a model under other names, and where it is.
_ELSEWHERE = {
    **dict.fromkeys(("generate", "run", "answer", "complete", "predict"), "m.prompt(text).generate(10).text goes on with a text"),
    **dict.fromkeys(("layers", "modules", "blocks"),
                    "m.n_layers is how many layers it has, and what leaves one is p[token][layer].resid_post, of a prompt p"),
    **dict.fromkeys(("tokenize", "encode", "tokens"), "the tokens of a text are m.prompt(text).tokens"),
}

#: The models of the enclosing ``with m:`` clauses, innermost last. Per thread
#: and per asyncio task, as torch's grad mode is.
_SCOPE: "contextvars.ContextVar[tuple]" = contextvars.ContextVar("witt_model", default=())


def current() -> "Model":
    """The model of the innermost enclosing ``with m:`` clause."""
    scope = _SCOPE.get()
    if not scope:
        raise RuntimeError("no model is in scope: write this under `with m:` "
                           "(m = witt.load(...)), or call it on the model, as m.prompt(...)")
    return scope[-1]


def prompt(text, **kw) -> "Prompt":
    """``m.prompt(text)`` for the model of the enclosing ``with m:`` clause."""
    return current().prompt(text, **kw)


def prompts(texts, **kw) -> "PromptGroup":
    """``m.prompts(texts)`` for the model of the enclosing ``with m:`` clause."""
    return current().prompts(texts, **kw)


def chat(messages, **kw) -> "Chat":
    """``m.chat(messages)`` for the model of the enclosing ``with m:`` clause."""
    return current().chat(messages, **kw)


def token(text: str) -> int:
    """``m.token(text)`` for the model of the enclosing ``with m:`` clause."""
    return current().token(text)


class Model:
    """A checkpoint and the backends that run it: makes prompts and computes
    lazy values. Made by ``witt.load``.

    Args:
        path: a Hugging Face model id or a checkpoint directory (the tokenizer
            and the model's shape facts are read from it).
        forward: the backend that runs forward passes and generation.
        grad: the backend that computes gradients (default: ``forward``).
        dtype, device: of the activations, as ``witt.load`` chose them.
        cache_bytes: the size limit of the store of hidden states (``witt.store``).
        tokenizer: used instead of the checkpoint's own.
        trust_remote_code: run the code the checkpoint brings along.
    """
    def __init__(self, path: str, forward: "Backend", grad: Optional["Backend"] = None, *,
                 dtype: torch.dtype = torch.float32, device: str = "cpu",
                 cache_bytes: int = 4 << 30, tokenizer=None, trust_remote_code: bool = False):
        from transformers import AutoConfig, AutoTokenizer

        self.path, self.dtype, self.device = path, dtype, device
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            path, trust_remote_code=trust_remote_code)
        config = AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code)
        self.spec = ModelSpec.from_hf_config(config, name=path)
        #: where a generation's text ends, and the generation itself with ``stop=True``
        self.eos_ids = _eos_ids(path, self.tokenizer, config)
        # Weak: a prompt nobody holds (no tensor, value or generation rooted in it)
        # is dropped, and the executor forgets its captures and samples with it.
        self._live: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self._gens: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self.engine = forward
        self.executor = Executor(self.spec, forward, forward if grad is None else grad,
                                 cache_bytes=cache_bytes, dtype=dtype)
        self._lock = threading.RLock()            # one plan at a time (a monitor runs in a thread)
        self._looks: Dict[tuple, list] = {}       # a line of the caller's -> [its code, runs for one look]
        self.last = None                          # the most recent compute's plan and timings
        # Activations that asked to keep their gradient (``retain_grad``), by handle.
        self._retained: "weakref.WeakValueDictionary[int, Any]" = weakref.WeakValueDictionary()

    def __getattr__(self, name: str):
        """What a model does not have: says where to look."""
        raise AttributeError(name if name[:1] == "_" else missing(self, name, _ELSEWHERE))

    # -- scope: ``with m:`` ---------------------------------------------------------
    def __enter__(self) -> "Model":
        """Make this the model of ``witt.prompt``, ``witt.prompts``, ``witt.chat``
        and ``witt.token`` until the clause ends. Clauses nest; leaving one
        restores the model of the clause around it. Nothing is loaded or closed."""
        _SCOPE.set(_SCOPE.get() + (self,))
        return self

    def __exit__(self, *exc) -> None:
        scope = _SCOPE.get()
        if not scope or scope[-1] is not self:
            raise RuntimeError("`with m:` clauses were left out of order")
        _SCOPE.set(scope[:-1])

    # -- prompts -------------------------------------------------------------------
    def prompt(self, text: Union[str, Sequence[int]], *,
               add_special_tokens: bool = True) -> "Prompt":
        """A prompt of ``text``, tokenized as the tokenizer does by default (with
        the BOS token a model like Gemma or Llama expects; Qwen and GPT-2 add
        none), or of token ids as given."""
        from .roots import Prompt
        if isinstance(text, str):
            ids = self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
            if not ids:
                raise ValueError(f"the text {text!r} has no tokens: a prompt needs at least one")
            return Prompt(self, ids, text)
        try:                                     # a tensor or an array: its ids, at C speed
            ids = list(map(operator.index, text.tolist() if hasattr(text, "tolist") else text))
        except TypeError:
            many = isinstance(text, (list, tuple)) and any(isinstance(t, str) for t in text)
            raise TypeError("a prompt is one text; several are m.prompts([...])" if many else
                            f"a prompt is a text (str) or token ids (a list of ints), "
                            f"not {type(text).__name__}") from None
        if not ids:
            raise ValueError("a prompt needs at least one token")
        return Prompt(self, ids)

    def prompts(self, texts: Sequence[Union[str, Sequence[int]]], **kw) -> "PromptGroup":
        """A prompt of each text (or list of token ids), as a group that runs together."""
        from .group import PromptGroup
        if isinstance(texts, str):
            raise TypeError(f"prompts takes a list of texts, m.prompts([{texts!r}, ...]); of one text it is "
                            f"m.prompt({texts!r})")
        return PromptGroup([self.prompt(t, **kw) for t in texts])

    def chat(self, messages: Union[str, List[Dict[str, str]]], *, add_generation_prompt: bool = True,
             **kw) -> "Chat":
        """A conversation, through the model's chat template: messages of a role
        and a content, or a text, which is one message of the user."""
        from .chat import Chat
        return Chat(self, messages, add_generation_prompt=add_generation_prompt, **kw)

    # -- the model's sizes and vocabulary ------------------------------------------
    @property
    def n_layers(self) -> int:
        return self.spec.n_layers

    @property
    def d_model(self) -> int:
        """Width of the residual stream (the model's hidden size)."""
        return self.spec.hidden_size

    @property
    def vocab_size(self) -> int:
        return self.spec.vocab_size

    def token(self, text: str) -> int:
        """The id of ``text`` as one token: ``m.token(" Paris")`` (mind the leading
        space: a word inside a sentence is usually spelled with it). Raises if the
        text is not exactly one token."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            pieces = self.tokenizer.convert_ids_to_tokens(ids)
            raise ValueError(f"{text!r} is {len(ids)} tokens, not one: {pieces}")
        return ids[0]

    def _register(self, prompt) -> None:
        self._live[prompt._ir_prompt.id] = prompt
        self.executor.adopt(prompt._ir_prompt.id, prompt._ir_prompt)
        weakref.finalize(prompt, self.executor.forget, prompt._ir_prompt.id)

    def _register_run(self, gen) -> None:
        self._gens[gen.run.id] = gen

    @property
    def _prompts(self) -> Mapping[str, ir.Prompt]:
        return _Held(self._live, "_ir_prompt")

    @property
    def _runs(self) -> Mapping[str, ir.Run]:
        return _Held(self._gens, "run")

    # -- computing -----------------------------------------------------------------
    def compute(self, *values):
        """Compute values, all in one plan of batched backend calls, and return
        them as plain tensors: one for one value, else a list. A tuple, list or
        dict of values comes back as the same structure
        (``compute(x.topk(3))`` is a (values, indices) pair). A generation in it
        is sampled in the same plan and comes back as its token ids; anything
        that is not lazy is returned as it is. A value computed from
        activations keeps its result: looking at it again costs nothing. An
        activation keeps none: its numbers are in the store, and looking at it
        again reads them there."""
        return self._compute(values[0] if len(values) == 1 else list(values))

    def _compute(self, tree, own: bool = True):
        """``compute``. ``own`` False, for who only looks at the values: they are
        what the store keeps, without a copy."""
        leaves = _leaves(tree)
        _refuse_unreadable(leaves)
        lazies = list({id(v): v for v in leaves if type(v) is ActivationRef and v._value is None}.values())
        gens = [v for v in leaves if _is_generation(v)]
        got, sampled = {}, {}
        if lazies or gens:
            out = self._evaluate([t._node for t in lazies], [g.run for g in gens])
            if out.executed and len(lazies) + len(gens) == 1 and not any(v.requires_grad for v in out.values):
                self._looked("value" if lazies else "generation")
            for t, value in zip(lazies, out.values):
                got[id(t)] = t._take(_delivered(value, t, own=own))
            for g in gens:
                sampled[id(g)] = torch.tensor(out.outputs[(g.run.prompt, g.run.version, g.run.id)])
        result = [(v._value if v._value is not None else got[id(v)]) if type(v) is ActivationRef
                  else sampled[id(v)] if _is_generation(v) else v for v in leaves]
        return _rebuild(tree, iter(result))

    @property
    def _busy(self) -> bool:
        """Whether this is a monitor's callback: the model is running its generation."""
        return getattr(DELIVERING, "active", False)

    def _evaluate(self, wants=(), runs=(), live=None):
        """One plan on the executor, one at a time."""
        if self._busy:
            raise RuntimeError("a monitor callback cannot compute: the model is running its "
                               "generation (iterate the monitor, or compute after run())")
        with self._lock:
            out = self.executor.evaluate(self._prompts, wants, runs, self._runs, live=live,
                                         differentiable=torch.is_grad_enabled())
        self.last = replace(out, values=[], _probes={})     # the plan and timings, and none of the numbers
        return out

    def _outputs(self, gen) -> List[int]:
        out = self._evaluate((), [gen.run])
        if out.executed:
            self._looked("generation")
        return list(out.outputs[(gen.run.prompt, gen.run.version, gen.run.id)])

    def _looked(self, what: str) -> None:
        """The model ran for one look. When the same line of the caller's has
        done that ``LOOKS`` times, it is likely a loop whose looks could be one
        run: say so, once. (Statements typed one by one are different code.)"""
        frame = sys._getframe(2)
        while frame is not None and frame.f_code.co_filename.startswith(_FRONT_END):
            frame = frame.f_back
        if frame is None or frame.f_code.co_filename.startswith(_WITT):       # witt's own methods
            return
        code, line = frame.f_code, frame.f_lineno
        if len(self._looks) > 1024:
            self._looks.clear()
        seen = self._looks.setdefault((id(code), line), [code, 0])            # held: its id stays its own
        seen[1] += 1
        if seen[1] == LOOKS:
            warnings.warn_explicit(TOGETHER[what].format(n=LOOKS), UserWarning, code.co_filename, line)

    # -- gradients: what torch.autograd.grad and ActivationRef.backward do with lazy tensors -----
    def _grad(self, outputs, inputs, *, grad_outputs=None, retain_graph=None, create_graph=False,
              allow_unused=None, is_grads_batched=False, materialize_grads=False):
        """``torch.autograd.grad(outputs, inputs)``: d outputs / d each input, an
        activation (a place) or a leaf tensor, in one forward and one backward
        on the torch backend."""
        from .ref import force
        # A value made trainable (``requires_grad_``) is the plain leaf it holds.
        inputs = [t._held if type(t) is ActivationRef and t._held is not None else t for t in inputs]
        places = [t for t in inputs if type(t) is ActivationRef]
        for t in places:
            if not t._is_place:
                raise TypeError("gradients are taken with respect to activations "
                                "(p[tokens][layers].module) and leaf tensors, not to a value "
                                "computed from them")
        if not places:                                   # leaves only: torch's own, on the values
            return torch.autograd.grad(
                force(list(outputs)), inputs, grad_outputs=force(grad_outputs),
                retain_graph=retain_graph, create_graph=create_graph, allow_unused=allow_unused,
                is_grads_batched=is_grads_batched, materialize_grads=materialize_grads)
        lazy_outs = [o for o in outputs if type(o) is ActivationRef]
        reads = {id(t): self._grad_reads(t) for t in places}
        if not allow_unused:
            _check_reaches([o._node for o in lazy_outs], [loc for t in places for loc in locations(t)],
                           self._prompts)
        flat = [rd for t in places for rd in reads[id(t)]]
        out = self._evaluate([o._node for o in lazy_outs] + flat)
        computed = iter(out.values[:len(lazy_outs)])
        real = [next(computed) if type(o) is ActivationRef else o for o in outputs]
        for o, value in zip(outputs, real):
            if type(o) is ActivationRef and o._value is None:
                o._take(_delivered(value, o))
        leaves = [t for t in inputs if type(t) is not ActivationRef]
        at_reads, at_leaves = out.gradients(
            real, flat, leaves, grad_outputs=force(grad_outputs), retain_graph=retain_graph,
            create_graph=create_graph, allow_unused=bool(allow_unused),
            is_grads_batched=is_grads_batched, materialize_grads=materialize_grads)
        by_read, by_leaf = iter(at_reads), iter(at_leaves)
        return tuple(_shaped([next(by_read) for _ in reads[id(t)]], t) if type(t) is ActivationRef
                     else next(by_leaf) for t in inputs)

    def _grad_reads(self, place) -> list:
        for loc in locations(place):
            problem = NO_GRAD.get(loc.module)
            if problem:
                raise SiteError(f"no gradient w.r.t. {loc.module}: {problem}")
        return [loc.read(grad=True) for loc in locations(place)]

    def _retain(self, place) -> None:
        """``place.retain_grad()``: a later backward through its state fills ``.grad``."""
        self._grad_reads(place)                          # refuses sites without a gradient now
        self._retained[id(place)] = place

    def _backward(self, t, gradient=None, retain_graph=None, create_graph=False, inputs=None):
        """``t.backward()``: leaf tensors accumulate ``.grad`` as in PyTorch, and
        so does every activation that asked to (``retain_grad()``) and that
        ``t`` depends on."""
        from .ref import force
        states = _states_read([t._node], self._prompts)
        kept = [h for h in list(self._retained.values())
                if all((loc.root._ir_prompt.id, loc.version) in states for loc in locations(h))]
        if not kept:
            t._force().backward(gradient=force(gradient), retain_graph=retain_graph,
                                create_graph=create_graph, inputs=inputs)
            return
        reads = {id(h): self._grad_reads(h) for h in kept}
        flat = [rd for h in kept for rd in reads[id(h)]]
        out = self._evaluate([t._node] + flat)
        value = out.values[0]
        t._take(_delivered(value, t))
        probes = out.probe_leaves(flat)
        value.backward(gradient=force(gradient), retain_graph=retain_graph, create_graph=create_graph,
                       inputs=None if inputs is None else [*inputs, *probes])
        grads = iter(out.probe_gradients(flat))
        for h in kept:
            g = _shaped([next(grads) for _ in reads[id(h)]], h)
            h._grad = g if h._grad is None else h._grad + g

    def _differentiable(self, t) -> bool:
        """Whether a value would carry a gradient: its graph, or an edit of a
        state it reads, holds a tensor that requires grad."""
        if not torch.is_grad_enabled():
            return False
        if ir.requires_grad(t._node):
            return True
        for pid, version in _states_read([t._node], self._prompts):
            prompt = self._prompts.get(pid)
            for patch in (prompt.patches[:version] if prompt is not None else ()):
                if patch.value is not None and ir.requires_grad(patch.value):
                    return True
        return False

    def __repr__(self) -> str:
        s = self.spec
        return (f"Model({self.path!r}, {s.n_layers} layers, d={s.hidden_size}, "
                f"engine={type(self.engine).__name__})")


class _Held(Mapping):
    """The prompts (or generations) somebody holds, by id, as the IR sees them.
    Each is looked up when it is asked for: a look at one prompt costs the same
    whether one or many thousand are alive."""

    def __init__(self, refs: "weakref.WeakValueDictionary[str, Any]", attr: str):
        self._refs, self._attr = refs, attr

    def __getitem__(self, key: str):
        return getattr(self._refs[key], self._attr)

    def __iter__(self):
        return iter(list(self._refs.keys()))

    def __len__(self) -> int:
        return len(self._refs)


#: Where this code is: witt, its front end, and torch, which calls it back.
_WITT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
_FRONT_END = (os.path.dirname(os.path.abspath(__file__)) + os.sep, os.path.join(_WITT, "__init__.py"),
              os.path.dirname(os.path.abspath(torch.__file__)) + os.sep)

#: Sites a gradient cannot be taken at, and why.
NO_GRAD = {
    "logits": "it is read-only; differentiate w.r.t. final_norm (the LM head's input), "
              "or note d log_softmax(z)[t] / dz = onehot(t) − softmax(z)",
    "attn_pattern": "its probabilities are formed inside the attention kernel; take it "
                    "w.r.t. attn_z (per head) or attn_out instead",
}


def _eos_ids(path: str, tokenizer, config) -> frozenset:
    """End-of-sequence ids: the tokenizer's, the model config's and the
    generation config's (a chat model ends its turn with its own, e.g. Qwen's
    <|im_end|>). The serving engines end a generation at any of them too."""
    found = [tokenizer.eos_token_id, getattr(config, "eos_token_id", None)]
    try:
        from transformers import GenerationConfig
        found.append(GenerationConfig.from_pretrained(path).eos_token_id)
    except (OSError, ValueError):                 # no generation config
        pass
    return frozenset(i for eos in found if eos is not None
                     for i in (eos if isinstance(eos, (list, tuple)) else [eos]))


def _is_generation(v) -> bool:
    from .roots import Generation
    return isinstance(v, Generation)


def _leaves(x) -> list:
    """The values in a (nested) tuple, list or dict, in order; anything else is one leaf."""
    if isinstance(x, dict):
        return [leaf for v in x.values() for leaf in _leaves(v)]
    if isinstance(x, (list, tuple)) and not isinstance(x, torch.Size):
        return [leaf for v in x for leaf in _leaves(v)]
    return [x]


def _refuse_unreadable(leaves) -> None:
    """A ref without a value (an address missing its module; a place that can
    only be edited: positions a generation will produce, a ragged group
    selection) has nothing to compute: say why, as reading it does."""
    for v in leaves:
        if type(v) is ActivationRef and v._meta is None:
            raise v._no_value()


def _rebuild(x, results):
    """``x``'s structure with its leaves replaced, in order, from ``results``."""
    if isinstance(x, dict):
        return {k: _rebuild(v, results) for k, v in x.items()}
    if isinstance(x, (list, tuple)) and not isinstance(x, torch.Size):
        vals = [_rebuild(v, results) for v in x]
        if isinstance(x, list):
            return vals
        if hasattr(x, "_fields"):                       # a namedtuple
            return type(x)(*vals)
        return tuple(vals) if type(x) is tuple else type(x)(vals)   # torch.return_types
    return next(results)


def _delivered(value, t, shape: bool = True, own: bool = True) -> torch.Tensor:
    """A computed value as its tensor promised it: that shape (``shape``: it
    promised one) and dtype, on the CPU, and the caller's own (``own``; else it
    may be a view of what the store keeps). Differentiable values stay on their
    graph."""
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    if shape and tuple(value.shape) != tuple(t.shape):
        raise RuntimeError(f"witt computed a value of shape {tuple(value.shape)} for a tensor "
                           f"of shape {tuple(t.shape)}: please report this")
    if value.dtype != t.dtype or value.device.type != "cpu":
        return value.to(device="cpu", dtype=t.dtype).contiguous()
    if value.requires_grad or not own:
        return value.contiguous()
    return value.clone(memory_format=torch.contiguous_format)


def _shaped(grads: list, place) -> torch.Tensor:
    """Gradients at a place's locations, in the place's shape, on the CPU."""
    locs = locations(place)
    parts = [g.reshape(loc.shape).cpu() for g, loc in zip(grads, locs)]
    return parts[0] if place._group is None else torch.stack(parts)


def _states_read(targets, prompts: Dict[str, ir.Prompt]) -> set:
    """Every (prompt, version) the values depend on: directly, or through the
    values of the patches of a state they read."""
    states, stack = set(), [rd for t in targets for rd in ir.reads_in(t)]
    while stack:
        rd = stack.pop()
        key = (rd.region.prompt, rd.version)
        if key in states:
            continue
        states.add(key)
        prompt = prompts.get(rd.region.prompt)
        for patch in (prompt.patches[:rd.version] if prompt is not None else ()):
            if patch.value is not None:
                stack.extend(ir.reads_in(patch.value))
    return states


def _check_reaches(targets, locs, prompts: Dict[str, ir.Prompt]) -> None:
    """Every location must be at a state the targets depend on. An activation
    keeps the version it was read at, so after an edit it names a state the
    metric no longer depends on: say so, instead of autograd's "does not
    require grad"."""
    states = _states_read(targets, prompts)
    for loc in locs:
        if (loc.root._ir_prompt.id, loc.version) not in states:
            reads = ", ".join(sorted(f"{p}@v{v}" for p, v in states)) or "no activation"
            raise ValueError(
                f"the output does not depend on {loc.label()}: it reads {reads}. An activation "
                f"keeps the version it was read at; read it again after the last edit")


def compute(*values):
    """Compute lazy values, all in one plan, as plain tensors. One value gives
    one tensor, several a list; a tuple, list or dict comes back as the same
    structure. A generation is sampled in the same plan and gives its token ids."""
    leaves = _leaves(list(values))
    _refuse_unreadable(leaves)
    models = {id(v._model): v._model for v in leaves if type(v) is ActivationRef or _is_generation(v)}
    if len(models) > 1:
        raise ValueError("values from two different models cannot be computed together")
    if not models:
        return values[0] if len(values) == 1 else list(values)      # nothing lazy
    return next(iter(models.values())).compute(*values)
