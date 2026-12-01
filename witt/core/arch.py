"""
Where each site lives in a model's module tree, per architecture family.

Backends find a site by hooking a module, and module trees differ by family:
where a norm sits relative to the residual add, what the router is called,
whether a layer has softmax attention. This table is where each site lives;
the rest of what differs by family is read from the model's config
(``ModelSpec.from_hf_config``: layer kinds, MoE layers; the final logit
soft-capping).

An anchor names a module and which of its tensors is the site's value:

    in      an input of the module, by parameter name ("" = the first one).
            Edited in place, so a stream edit also reaches the residual that
            aliases the same tensor.
    out     the module's output (the first element of a tuple)
    linear  HF only: the output of the one F.linear call inside a router, whose
            forward computes logits and top-k together
    fused   serving engines only (SGLang, vLLM): an add+norm call
            ``norm(x, residual)``. The stream is x + residual, and x is the
            component joining it. Keyed by the stream site the call completes:
            resid_pre (component: the previous layer's mlp_out), resid_mid
            (component: attn_out), or final_norm (the last layer's resid_post,
            whose norm output is final_norm).

Paths are relative to a decoder layer ("" is the layer itself) unless they
start with "/" (the model root). Alternatives are tried in order; the first
module that exists in a layer wins, and a site with none does not exist there.

SGLang models built on stage boundaries need only their inner sites here: the
residual stream is read at the boundaries, the same way for every such model.
SGLang's other models and vLLM's share one shape (both descend from the same
model code): a fused add+norm before attention and before the MLP. A table maps
a model class to its layout; a serving engine looks up the class, then the
checkpoint's architecture (a generic wrapper such as vLLM's Transformers
backend keeps the checkpoint's module tree), then its default.
"""
from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Anchor:
    path: str
    kind: str = "out"
    arg: str = ""


@dataclass(frozen=True)
class Layout:
    layers: str                              # path of the decoder-layer ModuleList
    sites: Dict[str, Tuple[Anchor, ...]]


def _a(*alternatives) -> Tuple[Anchor, ...]:
    return tuple(Anchor(*a) if isinstance(a, tuple) else Anchor(a) for a in alternatives)


# -- HF transformers -----------------------------------------------------------

_HF_PRE_NORM = Layout("model.layers", {           # Llama, Qwen, Mistral, Gemma 1, MoE, hybrids
    "embed": _a(("", "in", "hidden_states")),
    "attn_pattern": _a("self_attn"),                # output[1]: weights under eager attention
    "attn_z": _a(("self_attn.o_proj", "in")),
    "attn_out": _a("self_attn", "linear_attn"),
    "resid_mid": _a(("post_attention_layernorm", "in")),
    "router_logits": _a(("mlp.gate", "linear"), ("mlp.router", "linear")),
    "mlp_act": _a(("mlp.down_proj", "in")),
    "mlp_out": _a("mlp"),
    "resid_post": _a(""),
    "final_norm": _a("/model.norm"),
})
_HF_SANDWICH = Layout("model.layers", {            # Gemma 2/3: norms before and after each block
    **_HF_PRE_NORM.sites,
    "attn_out": _a("post_attention_layernorm"),
    "resid_mid": _a(("pre_feedforward_layernorm", "in")),
    "mlp_out": _a("post_feedforward_layernorm"),
})
_HF_POST_NORM = Layout("model.layers", {           # OLMo 2: norms after each block only
    **_HF_PRE_NORM.sites,
    "attn_out": _a("post_attention_layernorm"),
    "resid_mid": _a(("mlp", "in")),
    "mlp_out": _a("post_feedforward_layernorm"),
})
_HF_GPT2 = Layout("transformer.h", {
    "embed": _a(("", "in", "hidden_states")),
    "attn_pattern": _a("attn"),
    "attn_z": _a(("attn.c_proj", "in")),
    "attn_out": _a("attn"),
    "resid_mid": _a(("ln_2", "in")),
    "mlp_act": _a(("mlp.c_proj", "in")),
    "mlp_out": _a("mlp"),
    "resid_post": _a(""),
    "final_norm": _a("/transformer.ln_f"),
})

HF: Dict[str, Layout] = {
    "Gemma2ForCausalLM": _HF_SANDWICH,
    "Gemma3ForCausalLM": _HF_SANDWICH,
    "Olmo2ForCausalLM": _HF_POST_NORM,
    "GPT2LMHeadModel": _HF_GPT2,
}


def hf_layout(architecture: str) -> Layout:
    return HF.get(architecture, _HF_PRE_NORM)


# -- serving engines: fused add+norm before attention and before the MLP ----------

def _fused(inner: Dict[str, Tuple[Anchor, ...]], pre_mlp_norm: str) -> Layout:
    return Layout("model.layers", {
        **inner,
        "resid_pre": _a(("input_layernorm", "fused")),
        "resid_mid": _a((pre_mlp_norm, "fused")),
        "final_norm": _a(("/model.norm", "fused")),
    })


# -- SGLang ----------------------------------------------------------------------

_SGL_INNER = {
    "attn_z": _a(("self_attn.o_proj", "in"), ("o_proj", "in")),
    "router_logits": _a(("mlp.topk", "in", "router_logits"),
                        ("block_sparse_moe.topk", "in", "router_logits")),
    "mlp_act": _a(("mlp.down_proj", "in")),
}
SGL_STAGED = Layout("", _SGL_INNER)

SGL: Dict[str, Layout] = {
    "GemmaForCausalLM": _fused(_SGL_INNER, "post_attention_layernorm"),
    "Gemma2ForCausalLM": _fused(_SGL_INNER, "pre_feedforward_layernorm"),
    "Gemma3ForCausalLM": _fused(_SGL_INNER, "pre_feedforward_layernorm"),
    # Explicit residual adds: the same module tree as transformers.
    "Olmo2ForCausalLM": _HF_POST_NORM,
    "GPT2LMHeadModel": _HF_GPT2,
}


# -- vLLM ------------------------------------------------------------------------

_VLLM_INNER = {
    "attn_z": _a(("self_attn.o_proj", "in"), ("attn.o_proj", "in")),
    # The router's logits, as its gate projection returns them; the experts
    # route on that tensor, so an edit to it reroutes.
    "router_logits": _a("mlp.gate", "block_sparse_moe.gate", "mlp.router"),
    "mlp_act": _a(("mlp.down_proj", "in")),
}
VLLM_DEFAULT = _fused(_VLLM_INNER, "post_attention_layernorm")

VLLM: Dict[str, Layout] = {
    "Gemma2ForCausalLM": _fused(_VLLM_INNER, "pre_feedforward_layernorm"),
    "Gemma3ForCausalLM": _fused(_VLLM_INNER, "pre_feedforward_layernorm"),
    # Explicit residual adds: transformers' module tree (vLLM's own GPT-2, and
    # OLMo 2 through vLLM's Transformers backend).
    "Olmo2ForCausalLM": _HF_POST_NORM,
    "GPT2LMHeadModel": _HF_GPT2,
}


# -- resolution --------------------------------------------------------------------

def resolve(root: nn.Module, layer: nn.Module, anchor: Anchor) -> Optional[nn.Module]:
    base, path = (root, anchor.path[1:]) if anchor.path.startswith("/") else (layer, anchor.path)
    m = base
    for part in filter(None, path.split(".")):
        m = getattr(m, part, None)
        if not isinstance(m, nn.Module):
            return None
    return m


def find(root: nn.Module, layer: nn.Module, alternatives) -> Optional[Tuple[Anchor, nn.Module]]:
    """The first alternative that exists in this layer."""
    for anchor in alternatives:
        m = resolve(root, layer, anchor)
        if m is not None:
            return anchor, m
    return None


def input_index(module: nn.Module, name: str, required: bool = True) -> Optional[int]:
    """Position of the named input in the module's forward signature (None if
    the module has no such input and it is not required)."""
    if not name:
        return 0
    fn = module.forward
    if any(p.kind == p.VAR_POSITIONAL for p in inspect.signature(fn).parameters.values()):
        fn = getattr(module, "forward_native", fn)       # engine ops dispatch through *args
    params = [p for p in inspect.signature(fn).parameters.values()
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    index = next((i for i, p in enumerate(params) if p.name == name), None)
    if index is None and required:
        raise ValueError(f"{type(module).__name__}.forward has no input {name!r}")
    return index


def pick_input(args, kwargs, name: str, index: int):
    """The anchored input of one call, given by keyword or by position."""
    if name and name in kwargs:
        return kwargs[name]
    return args[index] if index is not None and index < len(args) else None


class _Unwrap:
    """A handle that puts a module's own forward back (``.remove()``, like a hook's)."""

    def __init__(self, module: nn.Module, had_own: bool, original):
        self.module, self.had_own, self.original = module, had_own, original

    def remove(self) -> None:
        if self.had_own:
            self.module.forward = self.original
        else:
            self.module.__dict__.pop("forward", None)


def hook_linear(module: nn.Module, on_output: Callable, active: Callable[[], bool]) -> List:
    """Hooks for a ``linear`` anchor. A router computes its logits with one
    F.linear call and selects experts in the same forward, so while ``module``
    runs (and ``active()``), that call's output goes through ``on_output``, which
    returns the value the router continues with. F.linear is swapped only for
    the thread running the router, and put back however the forward ends.
    Returns handles with ``remove()``."""
    had_own = "forward" in module.__dict__
    original = module.forward

    def forward(*args, **kwargs):
        if not active():
            return original(*args, **kwargs)
        plain, me = F.linear, threading.get_ident()

        def first_call(*a, **k):
            if threading.get_ident() != me:          # another thread's linear: untouched
                return plain(*a, **k)
            F.linear = plain                         # one call: the router's
            return on_output(plain(*a, **k))

        F.linear = first_call
        try:
            return original(*args, **kwargs)
        finally:
            if F.linear is first_call:               # the router never called it (or raised)
                F.linear = plain

    module.forward = forward
    return [_Unwrap(module, had_own, original)]
