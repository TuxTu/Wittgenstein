"""
PyTorch hooks on the module instances ``witt/core/arch.py`` anchors: how a
serving engine's model hands its sites' tensors to the runtime.

Engine-neutral: SGLang and vLLM build their decoder layers from the same kinds of
modules (projections, a fused add+norm ``norm(x, residual)``), so one set of
hooks serves both. Each hook's fast path, when no instrumented forward is
running, is one attribute read (``rt.ctx``).

The residual stream at a fused add+norm is held as two tensors: the component c
joining it and the residual r it joins (``join``). Edits change c and r in place
before the call; reads take the stream from the call's output.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from ...core import arch

Site = Tuple[int, str]


def stream_join(stage: str, layer: int) -> Tuple[Optional[Site], Site]:
    """(component, stream) where a component joins the residual stream: entering
    layer ``layer``'s attention ("attn": the previous layer's mlp_out completes its
    resid_post; layer 0's stream is the embedding alone; layer n_layers is the
    final norm) or its MLP ("ffn": attn_out completes resid_mid)."""
    if stage == "ffn":
        return (layer, "attn_out"), (layer, "resid_mid")
    if layer == 0:
        return None, (0, "embed")
    return (layer - 1, "mlp_out"), (layer - 1, "resid_post")


@dataclass
class Binding:
    """One anchored module and the sites its hooks serve.

    in/out: ``site`` is the module's input/output. fused: the call completes the
    stream ``site``, ``comp`` is the component joining it, and ``out`` the site of
    the norm's output, if any (final_norm). ``batch_first``: the model carries a
    leading batch dimension of one (vLLM's Transformers backend)."""

    module: torch.nn.Module
    anchor: arch.Anchor
    site: Site
    comp: Optional[Site] = None
    out: Optional[Site] = None
    logits: Optional[Site] = None      # the final norm's binding also serves logits reads
    batch_first: bool = False


def rows(x: torch.Tensor, batch_first: bool = False) -> torch.Tensor:
    """(tokens, features), aliasing x: an edit through a copy would be lost."""
    if batch_first:
        x = x[0]
    return x if x.dim() == 2 else x.view(x.shape[0], -1)


def not_separable(ctx, comp: Optional[Site]) -> None:
    if comp is not None and ctx.work(comp) is not None:
        ctx.work(comp).fail(f"{comp[1]}[{comp[0]}] is not separable on this model")


def join(rt, ctx, comp: Optional[Site], site: Site, c: torch.Tensor, r) -> bool:
    """Component c is about to be added to residual r (None: c is the whole
    stream). Applies the component's and the stream's edits; returns True when
    the stream was read here too (no separate read after the add)."""
    if comp is not None:
        rt.plain_site(ctx, comp, c)
    if r is None:
        rt.plain_site(ctx, site, c)
        return True
    rt.stream_pre(ctx, site, c, r)
    return False


def _in_hook(rt, b: Binding):
    index, name = arch.input_index(b.module, b.anchor.arg), b.anchor.arg

    def hook(module, args, kwargs):
        ctx = rt.ctx
        if ctx is not None and ctx.work(b.site) is not None:
            x = arch.pick_input(args, kwargs, name, index)
            if isinstance(x, torch.Tensor):
                rt.plain_site(ctx, b.site, rows(x, b.batch_first))
    return hook


def _out_hook(rt, b: Binding):
    def hook(module, args, kwargs, output):
        ctx = rt.ctx
        x = output[0] if isinstance(output, tuple) else output
        if ctx is None or not isinstance(x, torch.Tensor):
            return
        if ctx.work(b.site) is not None:
            rt.plain_site(ctx, b.site, rows(x, b.batch_first))
        if b.logits is not None and ctx.work(b.logits) is not None:
            rt.logits_site(ctx, rows(x, b.batch_first))
    return hook


def _fused_hooks(rt, b: Binding):
    """norm(x, residual): x joins the stream in the call. Without a residual the
    call normalizes the stream itself (layer 0, whose stream is the embedding)."""
    ri = arch.input_index(b.module, "residual")
    pi = arch.input_index(b.module, "post_residual_addition", required=False)
    sites = [s for s in (b.site, b.comp, b.out, b.logits) if s is not None]

    def pre(module, args, kwargs):
        ctx = rt.ctx
        if ctx is None or all(ctx.work(s) is None for s in sites):
            return
        x, r = args[0], arch.pick_input(args, kwargs, "residual", ri)
        if arch.pick_input(args, kwargs, "post_residual_addition", pi) is not None:
            for s in sites:
                if ctx.work(s) is not None:
                    ctx.work(s).fail(f"{s[1]}[{s[0]}]: the stream has a third addend here")
            return
        if r is None:
            not_separable(ctx, b.comp)
            rt.plain_site(ctx, b.site, x)
        else:
            join(rt, ctx, b.comp, b.site, x, r)

    def post(module, args, kwargs, output):
        ctx = rt.ctx
        if ctx is None or all(ctx.work(s) is None for s in sites):
            return
        if (isinstance(output, tuple) and arch.pick_input(args, kwargs, "residual", ri) is not None
                and arch.pick_input(args, kwargs, "post_residual_addition", pi) is None):
            rt.stream_post(ctx, b.site, rows(output[1]))
        normed = output[0] if isinstance(output, tuple) else output
        if b.out is not None and ctx.work(b.out) is not None:
            rt.plain_site(ctx, b.out, normed)
        if b.logits is not None and ctx.work(b.logits) is not None:
            rt.logits_site(ctx, normed)
    return pre, post


class Passable:
    """Decoder layer i of a model whose forward may stop early: past the last
    layer a forward has to run (``ForwardCtx.stop_after``), a layer hands on what
    that one returned, the very same objects, and does nothing. Every decoder's
    loop feeds a layer's result to the next, so to the final norm it is a model
    with fewer layers. A handle, as a hook's: ``remove`` restores the layer."""

    def __init__(self, rt, i: int, layer: torch.nn.Module):
        self.layer, body = layer, layer.forward

        @functools.wraps(body)
        def forward(*args, **kwargs):
            ctx = rt.ctx
            if ctx is None or ctx.stop_after is None:
                return body(*args, **kwargs)
            if i > ctx.stop_after:
                return ctx.passed
            out = body(*args, **kwargs)
            if i == ctx.stop_after:
                ctx.passed = out
            return out
        layer.forward = forward

    def remove(self) -> None:
        del self.layer.forward                 # back to the class's


def install(rt, bindings):
    """Register the hooks of a model's bindings on runtime ``rt``; returns
    removable handles."""
    handles = []
    for b in bindings:
        m = b.module
        if b.anchor.kind == "in":
            handles.append(m.register_forward_pre_hook(_in_hook(rt, b), with_kwargs=True))
        elif b.anchor.kind == "out":
            handles.append(m.register_forward_hook(_out_hook(rt, b), with_kwargs=True))
        elif b.anchor.kind == "fused":
            pre, post = _fused_hooks(rt, b)
            handles.append(m.register_forward_pre_hook(pre, with_kwargs=True))
            handles.append(m.register_forward_hook(post, with_kwargs=True))
        else:
            raise ValueError(f"anchor kind {b.anchor.kind!r} is not available in a serving engine")
    return handles
