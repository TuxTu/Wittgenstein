"""
Reference backend on HuggingFace transformers — the correctness oracle.

Deliberately independent of the SGLang runtime: it edits the *full* residual
stream with plain indexing, where the SGLang runtime edits SGLang's
(contribution, residual) pair with fused-path-preserving kernels. What it
shares is the specification: position windows (``witt.wire``) and what each
edit does (``witt.edits``).

It runs one request at a time with a manual prefill + one-token decode loop,
so each forward sees the same (position -> row) layout an SGLang forward sees.
Greedy decoding only; the oracle exists to check results, not to be fast.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..core import arch
from .. import edits
from ..core.sites import TORCH_ONLY_MODULES, ModelSpec
from ..wire import TOKENS, WireOp, WireProgram, WireResult, computed_limit, validate
from .base import BackendError, BackendRequest, BackendResult

Site = Tuple[int, str]


class _Request:
    """Ops and captures of one request, plus the window of the current forward."""

    def __init__(self, program: WireProgram, device, hidden_size: int = 0):
        self.ops: Dict[Site, list] = {}
        self.reads: Dict[Site, list] = {}
        self.sinks: Dict[Site, list] = {}          # feedback: (positions, buffer)
        self.filled: Dict[int, bool] = {}          # feedback buffer -> holds this step's source
        self.captured: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.visited: set = set()
        for op in program.ops:
            if op.kind == "feedback":                 # embed[p] = source[p − 1], one step behind
                buf = torch.zeros(hidden_size, device=device)
                self.filled[id(buf)] = False
                self.ops.setdefault((0, "embed"), []).append((WireOp(0, "embed", op.positions, "set"), buf))
                self.sinks.setdefault(tuple(op.source), []).append((op.positions.shift(-1), buf))
                continue
            v = None if op.value is None else op.value.to(device, torch.float32)
            self.ops.setdefault((op.layer, op.module), []).append((op, v))
        for rd in program.reads:
            self.reads.setdefault((rd.layer, rd.module), []).append(rd)
            self.captured[rd.name] = []
        self.pos0 = 0
        self.n = 0

    def visit(self, site: Site, x: torch.Tensor) -> None:
        if site not in self.ops and site not in self.reads and site not in self.sinks:
            return
        self.visited.add(site)
        # Batch is 1: (tokens, features). `view`, not `reshape`: an edit through a
        # silent copy would be lost, and an oracle must fail loudly instead.
        rows = x.view(-1, x.shape[-1])
        if rows.shape[0] != self.n:                # rows that are not this forward's positions
            raise BackendError(f"{site[1]}[{site[0]}] has {rows.shape[0]} rows in a forward of "
                               f"{self.n} positions: its anchor is not one row per position")
        for op, v in self.ops.get(site, ()):
            off, vidx = op.positions.window(self.pos0, self.n)
            if off.numel() == 0:
                continue
            if id(v) in self.filled:                # feedback: the source must have run first
                if off.numel() != 1 or not self.filled[id(v)]:
                    raise BackendError(f"feedback into embed at {(off + self.pos0).tolist()}: its "
                                       f"source position was not computed just before")
                self.filled[id(v)] = False
            off = off.to(rows.device)
            t = rows if op.cols is None else rows[:, op.cols[0]:op.cols[1]]
            if op.kind in edits.ROW_VALUED and v.dim() == 2:
                v = v[vidx.to(v.device)]
            t[off] = edits.apply(op.kind, t[off], v, op.scale)
        for rd in self.reads.get(site, ()):
            off, _ = rd.positions.window(self.pos0, self.n)
            if off.numel() == 0:
                continue
            t = rows if rd.cols is None else rows[:, rd.cols[0]:rd.cols[1]]
            self.captured[rd.name].append((off + self.pos0, t[off.to(rows.device)].float().cpu()))
        for positions, buf in self.sinks.get(site, ()):
            off, _ = positions.window(self.pos0, self.n)
            if off.numel() > 1:
                raise BackendError("several feedback sources in one forward: the oracle feeds "
                                   "one position per decode step")
            if off.numel():
                buf.copy_(rows[int(off[0])].float())
                self.filled[id(buf)] = True

    def result(self, limit: int) -> WireResult:
        reads = {}
        for name, chunks in self.captured.items():
            if not chunks:
                reads[name] = (torch.empty(0, dtype=torch.int64), torch.empty(0))
                continue
            pos = torch.cat([p for p, _ in chunks])
            data = torch.cat([d for _, d in chunks])
            order = torch.argsort(pos, stable=True)  # an explicit list's window is in list order
            pos, data = pos[order], data[order]
            if bool((pos[1:] == pos[:-1]).any()):
                raise BackendError(f"read {name!r} captured a position twice")
            keep = pos < limit
            reads[name] = (pos[keep], data[keep])
        return WireResult(reads=reads)


class ReferenceBackend:
    """Runs wire programs on a transformers decoder, hooked per ``arch.hf_layout``."""

    def __init__(self, model_path: str, *, dtype: torch.dtype = torch.float32,
                 device: str = "cuda", attn_implementation: str = "eager"):
        from transformers import AutoModelForCausalLM

        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, attn_implementation=attn_implementation)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=dtype, attn_implementation=attn_implementation)
        self.model = model.to(device).eval()
        self.device = device
        self.spec = ModelSpec.from_hf_config(model.config, name=model_path)
        self.layout = arch.hf_layout(type(model).__name__)
        self._run: Optional[_Request] = None
        self._handles = []
        self._install()

    # -- hooks -----------------------------------------------------------------
    def module(self, path: str, layer: int = 0) -> torch.nn.Module:
        """A module by its layout path, e.g. a site's anchor (used by tests)."""
        return arch.resolve(self.model, self.layers[layer], arch.Anchor(path))

    def _install(self) -> None:
        self.layers = arch.resolve(self.model, self.model, arch.Anchor("/" + self.layout.layers))
        last = len(self.layers) - 1
        h = self._handles
        for i, layer in enumerate(self.layers):
            for module, alternatives in self.layout.sites.items():
                if module in TORCH_ONLY_MODULES:
                    continue
                if (module == "embed" and i != 0) or (module == "final_norm" and i != last):
                    continue
                found = arch.find(self.model, layer, alternatives)
                exists = self.spec.missing(i, module) is None
                if (found is not None) != exists:
                    raise BackendError(f"layout and config disagree on {module}[{i}] "
                                       f"for {type(self.model).__name__}")
                if found is not None:
                    h.extend(self._hook((i, module), *found))

    def _hook(self, site: Site, anchor: arch.Anchor, m: torch.nn.Module):
        if anchor.kind == "out":
            def out(module, args, output):
                if self._run is not None:
                    self._run.visit(site, output[0] if isinstance(output, tuple) else output)
            return [m.register_forward_hook(out)]
        if anchor.kind == "in":
            # An in-place edit of this tensor is an edit of everything aliasing it:
            # the pre-norm stream *is* the residual the next block is added to.
            index = arch.input_index(m, anchor.arg)

            def pre(module, args, kwargs):
                if self._run is not None:
                    self._run.visit(site, arch.pick_input(args, kwargs, anchor.arg, index))
            return [m.register_forward_pre_hook(pre, with_kwargs=True)]
        if anchor.kind == "linear":
            def visit(out):
                self._run.visit(site, out)
                return out
            return arch.hook_linear(m, visit, lambda: self._run is not None)
        raise BackendError(f"anchor kind {anchor.kind!r} is not available on transformers")

    # -- execution -------------------------------------------------------------
    def execute(self, requests: Sequence[BackendRequest], on_rows=None) -> List[BackendResult]:
        """``on_rows``: a reference delivers each request's live rows when it ends."""
        results = []
        for i, r in enumerate(requests):
            res = self._execute_one(r)
            live = {rd.name for rd in r.program.reads if rd.live}
            if on_rows is not None and live:
                # Every computed position's token, as the serving runtime reports
                # them: a monitor sees every token, also where no value has a row.
                rows = {n: res.result.reads[n] for n in live if res.result.reads[n][0].numel()}
                ids = list(r.input_ids) + res.output_ids
                pos = torch.arange(computed_limit(len(r.input_ids), len(res.output_ids)))
                rows[TOKENS] = (pos, torch.tensor([ids[p] for p in pos.tolist()], dtype=torch.long))
                on_rows(i, rows)
            results.append(res)
        return results

    @torch.no_grad()
    def _execute_one(self, req: BackendRequest) -> BackendResult:
        if not req.sampling.greedy:
            raise BackendError("the HF reference backend decodes greedily only")
        validate(req.program, self.spec)
        _check_supported(req.program)
        run = _Request(req.program.by_layer(), self.device, self.spec.hidden_size)
        prompt_len, n_new = len(req.input_ids), req.max_new_tokens
        self._run = run
        try:
            ids = torch.tensor([req.input_ids], device=self.device)
            run.pos0, run.n = 0, prompt_len
            out = self.model(input_ids=ids, use_cache=True)
            past, output_ids = out.past_key_values, []
            if n_new > 0:
                tok = int(out.logits[0, -1].argmax())
                output_ids.append(tok)
                for k in range(1, n_new):
                    if tok in req.stop:
                        break
                    run.pos0, run.n = prompt_len + k - 1, 1
                    out = self.model(input_ids=torch.tensor([[tok]], device=self.device),
                                     past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    tok = int(out.logits[0, -1].argmax())
                    output_ids.append(tok)
        finally:
            self._run = None
        unreached = (set(run.ops) | set(run.reads) | set(run.sinks)) - run.visited
        if unreached:
            raise BackendError(f"sites with work were never reached: {sorted(unreached)}")
        res = run.result(computed_limit(prompt_len, len(output_ids)))
        res.reads = req.program.together(res.reads)
        return BackendResult(output_ids=output_ids, result=res)

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _check_supported(program: WireProgram) -> None:
    """The oracle reads raw activations at hooked sites; it refuses anything else
    rather than return a wrong or empty answer."""
    for rd in program.reads:
        if rd.transform is not None or rd.grad or rd.module == "logits" or rd.module in TORCH_ONLY_MODULES:
            raise BackendError(f"read {rd.name!r}: the reference backend reads raw activations "
                               "only (no transforms, gradients, logits or attention patterns)")
    for op in program.ops:
        if op.module in TORCH_ONLY_MODULES:
            raise BackendError(f"the reference backend does not edit {op.module}")
