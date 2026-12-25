"""
Torch backend: differentiable, batched execution of wire programs on a
transformers model.

The serving engines are for throughput; this one is for gradients. A request whose
edit values require grad, or that asks for a gradient probe, returns reads still
attached to the autograd graph, so anything computed from them can be
back-propagated into the edit values (steering vectors, learned interventions)
or into the activations themselves (attribution).

Autograd forbids changing a tensor that something saved for backward, so every
edit is out of place: hooks return new tensors instead of writing into the old
ones. The residual stream inside a layer (``resid_mid``) has no module boundary
that returns it; an edit there goes through the component that joins it,

    component' = op(residual + component) − residual,

the same algebra the serving runtime uses on its (contribution, residual) pair.
Reads observe the value the model actually computes from then on.

Batching: requests are bucketed by length and left-padded, so absolute position
p of request b is row b·T + pad_b + p. Generation (never differentiable) is a
batched decode over a KV cache. A differentiable request cannot generate:
generate first, then replay the generated tokens as a prompt.

One forward's work (which rows each edit and read touches, and what runs at a
site) is in ``forward.py``; this module loads the model, installs the hooks
and runs the batches.

Words: a *forward* is one call of the model over a batch (a prefill segment or
one decode step); ``forward.Forward`` is the plan of witt's work in one such
call (built by ``_plan``); ``_forward`` runs one; a layer's ``forward`` is
the model's own (``_wrap`` checkpoints it). A *request* is one
``BackendRequest``; a *window* its rows and positions in one forward.

Memory: a differentiable forward keeps every layer's activations until backward.
With checkpointing (``checkpoint=True``, or ``"auto"`` when a batch's estimated
activations would take a large share of free memory) each decoder layer keeps
only its input and is recomputed during backward. The recomputation runs with
the forward's state restored: edits re-apply identically, a gradient probe is
the same tensor, and captures are recomputed but not recorded again.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from ... import transforms
from ...core import arch
from ...core.sites import ModelSpec
from ...wire import TOKENS, WireResult, validate
from ..base import BackendError, BackendRequest, BackendResult
from . import forward
from .forward import Cell, Forward, Site, Stop


#: Sites reached through the layer structure rather than their own anchor: the
#: stream at layer boundaries, the components joining it (resid_mid through
#: attn_out), the final norm, attention patterns. Every other site of the
#: layout is hooked at its anchor.
_STRUCTURAL = frozenset({"embed", "attn_out", "resid_mid", "mlp_out", "resid_post", "final_norm",
                         "attn_pattern"})


class TorchBackend:
    """Differentiable, batched executor of wire programs on transformers models."""

    def __init__(self, model_path: Optional[str] = None, *, model=None,
                 dtype: torch.dtype = torch.bfloat16, device: str = "cuda",
                 attn_implementation: Optional[str] = None, max_batch_tokens: int = 1 << 15,
                 seed: int = 0, device_map=None, checkpoint: Union[bool, str] = "auto",
                 trust_remote_code: bool = False):
        """``device_map="auto"`` spreads a model too large for one GPU over all
        of them (layer by layer); edits and reads follow each layer's device.
        ``checkpoint``: recompute decoder layers during backward (True, False, or
        "auto": when a differentiable batch would fill free GPU memory)."""
        if checkpoint not in (True, False, "auto"):
            raise ValueError(f"checkpoint must be True, False or 'auto', not {checkpoint!r}")
        if model is None:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, attn_implementation=attn_implementation,
                device_map=device_map, trust_remote_code=trust_remote_code)
            if device_map is None:
                model = model.to(device)
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.spec = ModelSpec.from_hf_config(model.config, name=model_path or "")
        self.layout = arch.hf_layout(type(model).__name__)
        self.max_batch_tokens = max_batch_tokens
        self.checkpoint = checkpoint
        self.checkpointed = False          # whether the last differentiable forward did
        # Linear-attention (recurrent) layers, whose cache holds a running state.
        self.recurrent = (self.spec.attn_layers is not None
                          and len(self.spec.attn_layers) < self.spec.n_layers)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        cfg = model.config.get_text_config()
        self.softcap = getattr(cfg, "final_logit_softcapping", None)
        if (getattr(cfg, "attn_logit_softcapping", None) and attn_implementation is None
                and model.config._attn_implementation != "eager"):
            # Gemma 2 caps its attention logits, which fused kernels skip: they
            # would run a slightly different model. Eager is the model as defined.
            model.set_attn_implementation("eager")
        pad = getattr(cfg, "pad_token_id", None)
        self.pad_id = pad if isinstance(pad, int) else 0
        self._fwd: Optional[Forward] = None
        self._handles = []
        self._wrapped: List[torch.nn.Module] = []
        self._install()

    # -- hooks -----------------------------------------------------------------
    def _install(self) -> None:
        root = self.model
        self.layers = arch.resolve(root, root, arch.Anchor("/" + self.layout.layers))
        last = len(self.layers) - 1
        sites = self.layout.sites
        h = self._handles
        for i, layer in enumerate(self.layers):
            self._wrap(layer)
            h.append(layer.register_forward_pre_hook(self._layer_in(i), with_kwargs=True))
            h.append(layer.register_forward_hook(self._layer_out(i)))
            for module, hook in (("attn_out", self._component(i, "attn_out", "resid_mid")),
                                 ("mlp_out", self._component(i, "mlp_out", None))):
                found = arch.find(root, layer, sites[module])
                if found is None:
                    raise BackendError(f"{module}[{i}] has no anchor in {type(root).__name__}")
                h.append(found[1].register_forward_hook(hook))
            found = arch.find(root, layer, sites.get("attn_pattern", ()))
            if (found is not None) != (self.spec.missing(i, "attn_pattern") is None):
                raise BackendError(f"layout and config disagree on attn_pattern[{i}]")
            if found is not None:
                h.append(found[1].register_forward_pre_hook(self._knockout(i), with_kwargs=True))
                h.append(found[1].register_forward_hook(self._pattern(i)))
            for module in sorted(sites.keys() - _STRUCTURAL):       # attn_z, router_logits, ...
                found = arch.find(root, layer, sites[module])
                if (found is not None) != (self.spec.missing(i, module) is None):
                    raise BackendError(f"layout and config disagree on {module}[{i}]")
                if found is not None:
                    h.extend(self._inner((i, module), *found))
        norm = self.final_norm = arch.resolve(root, root, sites["final_norm"][0])
        h.append(norm.register_forward_hook(self._final_norm(last)))

    def _wrap(self, layer: torch.nn.Module) -> None:
        """Checkpoint the layer's body when the forward asks for it. Its pre- and
        post-hooks (embed, resid_post) stay outside the recomputed region."""
        body = layer.forward

        def forward(*args, **kwargs):
            f = self._fwd
            if f is None or not f.checkpoint or f.recomputing or not torch.is_grad_enabled():
                return body(*args, **kwargs)
            return _checkpoint(body, *args, use_reentrant=False,
                               context_fn=lambda: (nullcontext(), self._recompute(f)), **kwargs)
        layer.forward = forward
        self._wrapped.append(layer)

    @contextmanager
    def _recompute(self, f: Forward):
        """During backward: the forward's edits, probes and attention
        implementation, without recording reads."""
        saved, self._fwd = self._fwd, f
        f.recomputing = True
        try:
            with self._attention(f):
                yield
        finally:
            f.recomputing = False
            self._fwd = saved

    @contextmanager
    def _attention(self, f: Forward):
        """Switch the attention implementation for one forward (eager when it
        reads attention patterns: fused kernels never form them)."""
        current = self.model.config._attn_implementation
        if f.attention is None or f.attention == current:
            yield
            return
        self.model.set_attn_implementation(f.attention)
        try:
            yield
        finally:
            self.model.set_attn_implementation(current)

    def _knockout(self, i: int):
        """Blocked query -> key edges become −∞ (the dtype's minimum) in the
        attention mask the module receives, per head: eager softmax then spreads
        each query's attention over the keys left."""
        site = (i, "attn_pattern")

        def pre(module, args, kwargs):
            f = self._fwd
            ops = None if f is None else f.edits.get(site)
            if not ops:
                return None
            x = args[0] if args else kwargs["hidden_states"]
            B, Tq = x.shape[0], x.shape[1]
            mask = kwargs.get("attention_mask")
            if mask is None:
                raise BackendError(f"attn_pattern[{i}]: no attention mask to extend")
            H, Tk = self.spec.n_heads, mask.shape[-1]
            m = mask.expand(B, H, Tq, Tk).clone()
            low = torch.finfo(m.dtype).min
            for e in ops:
                blocked = torch.zeros(H, e.keys, dtype=torch.bool, device=m.device)
                k = min(e.keys, e.value.shape[1])        # keys past the mask stay open
                blocked[:, :k] = e.value[:, :k].to(m.device) > 0
                free = (~blocked).int().cumsum(dim=1) > 0        # a free key at or before
                pos = e.positions.to(m.device)
                if not bool(free[:, pos].all()):
                    raise BackendError(f"attn_pattern[{i}]: a block leaves some query no key to "
                                       f"attend to (every key up to it is blocked)")
                avail = min(e.keys, Tk - e.key_offset)
                hs, ks = blocked[:, :avail].nonzero(as_tuple=True)
                rows = e.rows.to(m.device)
                b, q = rows // Tq, rows % Tq
                m[b[:, None], hs[None, :], q[:, None], (ks + e.key_offset)[None, :]] = low
            return args, {**kwargs, "attention_mask": m}
        return pre

    def _pattern(self, i: int):
        site = (i, "attn_pattern")

        def hook(module, args, output):
            f = self._fwd
            if f is None or site not in f.captures:
                return None
            w = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if w is None:
                raise BackendError(f"attn_pattern[{i}]: the attention module returned no weights")
            B, H, Tq, Tk = w.shape
            rows = w.transpose(1, 2).reshape(B * Tq, H, Tk)
            for cap in f.captures[site]:
                x = rows.index_select(0, cap.rows.to(rows.device))[:, :, cap.key_offset:]
                x = F.pad(x, (0, cap.keys - x.shape[-1]))      # keys not computed yet: zero
                f.capture(cap, x.reshape(len(cap.rows), H * cap.keys))
            return None
        return hook

    def _layer_in(self, i: int):
        def hook(module, args, kwargs):
            f = self._fwd
            if f is None:
                return None
            x = args[0] if args else kwargs["hidden_states"]
            if i == 0 and f.busy((0, "embed")):
                x = f.observe((0, "embed"), f.apply((0, "embed"), x))
                if args:
                    args = (x,) + tuple(args[1:])
                else:
                    kwargs = {**kwargs, "hidden_states": x}
            f.layer_input[i] = x
            return args, kwargs
        return hook

    def _layer_out(self, i: int):
        site = (i, "resid_post")

        def hook(module, args, output):
            f = self._fwd
            if f is None:
                return None
            if f.busy(site):
                y = output[0] if isinstance(output, tuple) else output
                y = f.observe(site, f.apply(site, y))
                output = (y,) + tuple(output[1:]) if isinstance(output, tuple) else y
            if f.stop_after == i:
                raise Stop()
            return output
        return hook

    def _component(self, i: int, module: str, stream: Optional[str]):
        """The hook on layer i's component output ``module`` (attn_out, mlp_out),
        which joins the stream ``stream`` (resid_mid, resid_post) or nothing. It
        applies the component's own edits and reads; then, for the stream site,
        the edits rewritten as ``c' = op(r + c) − r`` (r: the layer input it is
        added to) and the stream's reads of ``r + c'``. Returns the new output."""
        comp, stream_site = (i, module), (None if stream is None else (i, stream))

        def hook(m, args, output):
            f = self._fwd
            if f is None or not (f.busy(comp) or (stream_site and f.busy(stream_site))):
                return None
            c = output[0] if isinstance(output, tuple) else output
            c = f.observe(comp, f.apply(comp, c))
            if stream_site is not None and f.busy(stream_site):
                r = f.layer_input[i].to(c.device)    # split models: the input may sit one GPU back
                if stream_site in f.edits:
                    c = f.apply(stream_site, r + c) - r
                c = f.observe(stream_site, c, residual=r)
            return (c,) + tuple(output[1:]) if isinstance(output, tuple) else c
        return hook

    def _inner(self, site: Site, anchor: arch.Anchor, m: torch.nn.Module):
        if anchor.kind == "in":
            index = arch.input_index(m, anchor.arg)

            def pre(module, args, kwargs):
                f = self._fwd
                if f is None or not f.busy(site):
                    return None
                x = arch.pick_input(args, kwargs, anchor.arg, index)
                x = f.observe(site, f.apply(site, x))
                if anchor.arg and anchor.arg in kwargs:
                    return args, {**kwargs, anchor.arg: x}
                return tuple(args[:index]) + (x,) + tuple(args[index + 1:]), kwargs
            return [m.register_forward_pre_hook(pre, with_kwargs=True)]
        if anchor.kind == "linear":
            return arch.hook_linear(m, lambda out: self._fwd.observe(site, self._fwd.apply(site, out)),
                                    lambda: self._fwd is not None and self._fwd.busy(site))
        raise BackendError(f"anchor kind {anchor.kind!r} for {site} is not supported")

    def _final_norm(self, last: int):
        site, logits_site = (last, "final_norm"), (last, "logits")

        def hook(module, args, output):
            f = self._fwd
            if f is None:
                return None
            if f.busy(site) or f.busy(logits_site):
                y = output[0] if isinstance(output, tuple) else output
                y = f.observe(site, f.apply(site, y))
                caps = f.captures.get(logits_site)
                if caps:
                    f.capture_all(caps, y.reshape(-1, y.shape[-1]), logits=True)
                output = (y,) + tuple(output[1:]) if isinstance(output, tuple) else y
            if f.stop_after == last + 1:          # nothing needs the LM head's logits
                raise Stop()
            return output
        return hook

    def _unembed(self, normed: torch.Tensor, ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Logits of final-norm rows, and the model's final soft-capping. ``ids``:
        only those tokens' (n, k), from just their rows of the head."""
        head = self.model.lm_head
        x = normed.to(head.weight.device)
        if ids is None:
            z = head(x)
        elif type(head) is torch.nn.Linear:
            ids = ids.to(head.weight.device)
            z = torch.nn.functional.linear(x, head.weight.index_select(0, ids),
                                           None if head.bias is None else head.bias.index_select(0, ids))
        else:                                  # a head whose weight is not a plain matrix
            z = head(x).index_select(-1, ids.to(x.device))
        if self.softcap:
            z = torch.tanh(z / self.softcap) * self.softcap
        return z

    def _lens(self, rows: torch.Tensor, translator: Optional[torch.Tensor],
              ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Logits of residual-stream rows (``ids``: only those tokens'). ``forward``,
        not the module call: the final norm's own hooks (its edits and reads)
        belong to the real stream."""
        x = transforms.translate(rows, translator)
        dev = next((w.device for w in self.final_norm.parameters()), x.device)
        normed = self.final_norm.forward(x.to(dev))
        return self._unembed(normed[0] if isinstance(normed, tuple) else normed, ids)

    # -- execution -------------------------------------------------------------
    def execute(self, requests: Sequence[BackendRequest], on_rows=None) -> List[BackendResult]:
        """Batches of similar length; differentiable requests never share a batch
        with the rest (their forward keeps the autograd graph, theirs does not).
        ``on_rows``: live rows, handed over after each forward, in this thread."""
        for r in requests:
            validate(r.program, self.spec)
        programs = [r.program for r in requests]
        requests = [replace(r, program=r.program.by_layer()) for r in requests]
        deliver = None if on_rows is None else (lambda i, rows: on_rows(i, programs[i].together(rows)))
        results: List[Optional[BackendResult]] = [None] * len(requests)
        grad = [self._differentiable(r) for r in requests]
        order = sorted(range(len(requests)), key=lambda i: (grad[i], len(requests[i].input_ids)))
        batch: List[int] = []
        for i in order:
            if self.recurrent and forward.cut(requests[i]):
                # A linear-attention cache drops the padding mask once it holds
                # state: a prefill cut into segments runs unpadded, alone.
                self._run_batch(requests, [i], results, deliver)
                continue
            longest = len(requests[i].input_ids) + requests[i].max_new_tokens
            if batch and (grad[batch[0]] != grad[i]
                          or (len(batch) + 1) * longest > self.max_batch_tokens):
                self._run_batch(requests, batch, results, deliver)
                batch = []
            batch.append(i)
        if batch:
            self._run_batch(requests, batch, results, deliver)
        for program, res in zip(programs, results):
            res.result.reads = program.together(res.result.reads)
        return results

    @staticmethod
    def _differentiable(req: BackendRequest) -> bool:
        return (any(op.value is not None and op.value.requires_grad for op in req.program.ops)
                or any(r.grad for r in req.program.reads))

    def _run_batch(self, requests, idx: List[int], results, on_rows=None) -> None:
        reqs = [requests[i] for i in idx]
        # batch row b's live rows go to the caller's request idx[b]
        deliver = None if on_rows is None else (lambda b, rows: on_rows(idx[b], rows))
        grad = any(self._differentiable(r) for r in reqs)
        if grad and any(r.max_new_tokens > 0 for r in reqs):
            raise BackendError("generation is not differentiable: generate first, then replay "
                               "the generated tokens as a prompt")
        ctx = torch.enable_grad() if grad else torch.inference_mode()
        with ctx:
            raw = self._generate(reqs, keep_graph=grad, deliver=deliver)
        # Assembled outside inference mode: the concatenation makes ordinary
        # tensors, which later differentiable work may save for backward.
        for i, out in zip(idx, self._results(reqs, *raw)):
            results[i] = out

    def _generate(self, reqs: List[BackendRequest], keep_graph: bool, deliver=None):
        """Every forward of a batch: (read chunks, probes, generated tokens) per
        request. ``deliver(b, rows)``: each forward's live rows, as it ends."""
        dev = self.device
        B = len(reqs)
        lens = [len(r.input_ids) for r in reqs]
        T = max(lens)
        pads = [T - n for n in lens]
        steps = max(r.max_new_tokens for r in reqs)
        ids = torch.full((B, T), self.pad_id, dtype=torch.long)
        mask = torch.ones((B, T + steps), dtype=torch.long)     # of the tokens to come, too
        for b, r in enumerate(reqs):
            ids[b, pads[b]:] = torch.tensor(r.input_ids, dtype=torch.long)
            mask[b, :pads[b]] = 0
        ids, mask = ids.to(dev), mask.to(dev)
        pos_ids = (mask.cumsum(-1) - 1).clamp_min(0)
        chunks: List[Dict[str, list]] = [dict() for _ in reqs]
        probes: List[Dict[str, torch.Tensor]] = [dict() for _ in reqs]
        generated: List[List[int]] = [[] for _ in reqs]
        left = [r.max_new_tokens for r in reqs]            # tokens each may still get (0: it is done)

        # prefill: every prompt position, in one forward unless fed-back positions
        # inside the input cut it into segments
        feedback: Dict[int, Cell] = {}
        segments = forward.segments(reqs, pads, T)
        if keep_graph and len(segments) > 1 and self.recurrent:
            raise BackendError(
                "gradients through fed-back states need softmax attention in every layer: "
                f"{type(self.model).__name__}'s linear-attention cache overwrites its state in "
                "place from step to step, which autograd cannot follow")
        past, tokens = None, None
        gen = self.generator
        if any(r.sampling.seed is not None for r in reqs):     # per request: batch-independent
            gen = [self.generator if r.sampling.seed is None else
                   torch.Generator(device=self.device).manual_seed(r.sampling.seed) for r in reqs]
        for i, (s, e) in enumerate(segments):
            last, W = i == len(segments) - 1, e - s
            windows = []
            for b in range(B):
                first = max(s, pads[b])
                windows.append((W * b + first - s, first - pads[b], max(0, e - first)))
            fwd = self._plan(windows, reqs, pads, prefill=True, feedback=feedback)
            if steps == 0 and last:
                fwd.stop_after = fwd.last_needed_layer(self.spec.n_layers)
            fwd.checkpoint = keep_graph and self._checkpoints(B * W)
            if keep_graph:
                self.checkpointed = fwd.checkpoint
            out = self._forward(fwd, input_ids=ids[:, s:e], attention_mask=mask[:, :e],
                                position_ids=pos_ids[:, s:e], past_key_values=past,
                                use_cache=steps > 0 or not last)
            if last and steps > 0:
                tokens = sample(out.logits[:, -1], reqs, gen)
            _hand_over(deliver, fwd.collect(chunks, probes, tokens if last else None, keep_graph),
                       reqs, generated, windows)
            past = out.past_key_values if out is not None else None
        for k in range(1, steps + 1):
            for b, token in enumerate(tokens.tolist()):
                if left[b]:
                    generated[b].append(token)
                    left[b] = 0 if generated[b][-1] in reqs[b].stop else left[b] - 1
            if not any(left):
                break
            here = T + k - 1                                # the column of the tokens fed back now
            steps_at = [(b, lens[b] + k - 1, 1) if left[b] else (b, 0, 0) for b in range(B)]
            fwd = self._plan(steps_at, reqs, pads, prefill=False, feedback=feedback)
            out = self._forward(fwd, input_ids=tokens[:, None], attention_mask=mask[:, :here + 1],
                                position_ids=pos_ids[:, here:here + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            tokens = sample(out.logits[:, -1], reqs, gen)
            _hand_over(deliver, fwd.collect(chunks, probes, tokens, keep_graph), reqs, generated, steps_at)
        return chunks, probes, generated

    @staticmethod
    def _results(reqs, chunks, probes, generated) -> List[BackendResult]:
        results = []
        for b, r in enumerate(reqs):
            reads = {}
            for rd in r.program.reads:
                parts = chunks[b].get(rd.name, [])
                if parts:
                    pos = torch.cat([p for p, _ in parts])
                    data = torch.cat([d for _, d in parts])
                else:
                    pos, data = torch.empty(0, dtype=torch.long), torch.empty(0)
                reads[rd.name] = (pos, data)
            results.append(BackendResult(output_ids=generated[b],
                                         result=WireResult(reads=reads, probes=probes[b])))
        return results

    def _plan(self, windows, reqs, pads, prefill: bool, feedback: Dict[int, Cell]) -> Forward:
        return forward.plan(windows, reqs, pads, prefill, feedback, self.device,
                            self._unembed, self._lens)

    def _forward(self, fwd: Forward, **kwargs):
        if any(m == "attn_pattern" for _, m in (*fwd.captures, *fwd.edits)):
            fwd.attention = "eager"
        self._fwd = fwd
        try:
            with self._attention(fwd):
                return self.model(**kwargs, logits_to_keep=1)
        except Stop:
            return None                      # everything needed was observed
        finally:
            self._fwd = None

    def _checkpoints(self, tokens: int) -> bool:
        """Whether a differentiable forward over ``tokens`` rows checkpoints its layers."""
        if self.checkpoint != "auto":
            return bool(self.checkpoint)
        if self.device.type != "cuda":
            return False
        s = self.spec
        # Saved for backward per token and layer, roughly: attention projections and
        # output, norms and residual adds (~8d), the MLP's gate, up and activation
        # (~4 d_ff, more for MoE experts' rows), all in the model dtype.
        per_token = (8 * s.hidden_size + 4 * (s.intermediate_size or 4 * s.hidden_size)) * s.n_layers
        free, _ = torch.cuda.mem_get_info(self.device)
        # Blocks this process's allocator holds but does not use are free to it too.
        free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        return tokens * per_token * self.dtype.itemsize > free // 2

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for layer in self._wrapped:
            del layer.forward                  # back to the class's forward
        self._wrapped.clear()


def sample(logits: torch.Tensor, reqs: Sequence[BackendRequest], generator) -> torch.Tensor:
    """One token per row: greedy at temperature 0, else from the softmax at the
    request's temperature, cut to its top-k tokens, then to the smallest set
    reaching top_p (nucleus). ``generator``: the backend's, or one per row (a
    seeded request's own, so its sample does not depend on its batch)."""
    dev = logits.device
    greedy = logits.argmax(-1)
    if all(r.sampling.temperature == 0 for r in reqs):
        return greedy
    temps = torch.tensor([r.sampling.temperature for r in reqs], device=dev, dtype=torch.float32)
    z = logits.float() / temps.clamp_min(1e-6)[:, None]
    V = z.shape[-1]
    ks = [r.sampling.top_k if 0 < r.sampling.top_k < V else V for r in reqs]
    if min(ks) < V:                         # below each row's k-th largest: never sampled
        k = torch.tensor(ks, device=dev)
        kth = z.topk(max(ks), dim=-1).values.gather(1, (k - 1)[:, None])
        z = z.masked_fill(z < kth, float("-inf"))
    probs = torch.softmax(z, dim=-1)
    if any(r.sampling.top_p < 1 for r in reqs):     # outside the smallest set reaching top_p: never
        ps = torch.tensor([r.sampling.top_p for r in reqs], device=dev, dtype=torch.float32)
        sp, idx = probs.sort(dim=-1, descending=True)
        sp = sp.masked_fill(sp.cumsum(-1) - sp >= ps[:, None], 0.0)
        probs = torch.zeros_like(probs).scatter_(1, idx, sp)
    if isinstance(generator, torch.Generator):
        sampled = torch.multinomial(probs, 1, generator=generator)[:, 0]
    else:
        sampled = torch.cat([torch.multinomial(probs[i:i + 1], 1, generator=g)[:, 0]
                             for i, g in enumerate(generator)])
    return torch.where(temps == 0, greedy, sampled)


def _hand_over(deliver, live, reqs, generated, windows) -> None:
    """One forward's live rows, and the input token at every position each
    monitored request computed in it (``windows[b]`` = (row, first position,
    count)): a prompt's token, or one generated before this forward. Every
    position's, as the serving runtime reports them, so a monitor sees each
    token even where none of its values has a row."""
    if deliver is None:
        return
    for b, (_, pos0, n) in enumerate(windows):
        if not n or not any(rd.live for rd in reqs[b].program.reads):
            continue
        rows = live.get(b, {})
        ids = list(reqs[b].input_ids) + generated[b]
        pos = torch.arange(pos0, pos0 + n)
        rows[TOKENS] = (pos, torch.tensor([ids[p] for p in pos.tolist()], dtype=torch.long))
        deliver(b, rows)
