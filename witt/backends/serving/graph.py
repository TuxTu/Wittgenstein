"""
CUDA-graph-resident decode edits (docs/sglang-integration.md §4.1).

Configured sites (``WITT_GRAPH_SITES``, fixed when the engine starts) get two
static buffers each, sized for the largest decode graph batch: ``delta``, added
to the site, and ``cap``, which receives the result. While the engine captures
its decode graphs (SGLang: ``sglang/plugin.py``), the hooks run as in any
forward with a capture context (``capture_ctx``), whose work at each resident
site is those two kernels. A
decode batch whose every edit is an add and every read is at a resident site
then keeps its graph: its deltas are written into the buffers before the
replay, and its reads gathered from the capture buffers after.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import torch

from .forward import ForwardCtx, Site, SiteWork, apply_plain

log = logging.getLogger("witt.serving")

#: Sites whose edits and reads can live inside decode CUDA graphs: the
#: residual stream and the components joining it.
GRAPH_MODULES = frozenset({"embed", "attn_out", "resid_mid", "mlp_out", "resid_post"})
ENV_GRAPH_SITES = "WITT_GRAPH_SITES"


@dataclass
class GraphSite:
    """Static buffers captured into every decode graph: ``delta`` is added to the
    site, ``cap`` receives it. Rows beyond the batch are padding."""
    delta: torch.Tensor
    cap: torch.Tensor
    used: bool = False


def parse_graph_sites(spec_json: Optional[str], n_layers: int) -> List[Site]:
    """``{"resid_post": "all" | [layers], ...}`` -> canonical sites."""
    if not spec_json:
        return []
    sites = []
    for module, layers in json.loads(spec_json).items():
        if module not in GRAPH_MODULES:
            raise ValueError(f"{module} cannot be CUDA-graph resident; valid: {sorted(GRAPH_MODULES)}")
        ls = range(n_layers) if layers == "all" else [l + n_layers if l < 0 else l for l in layers]
        if module == "embed":
            ls = [0]
        sites.extend((l, module) for l in ls)
    return sorted(set(sites))


class ResidentSites:
    """The configured sites' buffers, and what a capture, a replay and the
    forward after it do with them."""

    def __init__(self) -> None:
        self.sites: Dict[Site, GraphSite] = {}
        self.bypasses = 0                      # instrumented decode batches that ran eagerly

    def __bool__(self) -> bool:
        return bool(self.sites)

    def prepare(self, n_layers: int, hidden_size: int, max_bs: int, dtype, device) -> None:
        """Before the engine captures its decode graphs: allocate the configured sites'
        buffers, which the capture then records into every graph."""
        self.sites = {}
        try:
            sites = parse_graph_sites(os.environ.get(ENV_GRAPH_SITES), n_layers)
        except Exception as e:  # noqa: BLE001
            log.error("witt: ignoring %s: %s", ENV_GRAPH_SITES, e)
            return
        for site in sites:
            self.sites[site] = GraphSite(torch.zeros(max_bs, hidden_size, dtype=dtype, device=device),
                                         torch.zeros(max_bs, hidden_size, dtype=dtype, device=device))
        if self.sites:
            log.info("witt: %d CUDA-graph-resident sites", len(self.sites))

    # -- capture: the kernels recorded into the graph ---------------------------
    def capture_ctx(self) -> ForwardCtx:
        """The context of a decode-graph capture: every resident site has work."""
        return ForwardCtx(sites={site: SiteWork() for site in self.sites}, states=[], rows=0,
                          capture=True)

    def record_plain(self, site: Site, x: torch.Tensor) -> None:
        g = self.sites.get(site)
        if g is not None:
            x.add_(g.delta[:x.shape[0]])
            g.cap[:x.shape[0]].copy_(x)

    def record_stream_pre(self, site: Site, c: torch.Tensor) -> None:
        g = self.sites.get(site)
        if g is not None:
            c.add_(g.delta[:c.shape[0]])               # moving the contribution moves the stream

    def record_stream_post(self, site: Site, written: torch.Tensor) -> None:
        g = self.sites.get(site)
        if g is not None:
            n = min(written.shape[0], g.cap.shape[0])
            g.cap[:n].copy_(written[:n])

    # -- replay -------------------------------------------------------------------
    def compatible(self, ctx: ForwardCtx) -> bool:
        """Every edit is an add at a resident site, and every read is at one."""
        if not self.sites:
            return False
        for site, work in ctx.sites.items():
            if site not in self.sites or any(g.kind != "add" for g in work.groups):
                return False
        return True

    def fill(self, ctx: ForwardCtx) -> None:
        """Write this batch's deltas into the static buffers, just before replay."""
        for site, gs in self.sites.items():
            work = ctx.work(site)
            if work is not None and work.groups:
                if gs.used:
                    gs.delta.zero_()
                for g in work.groups:
                    apply_plain(gs.delta, g)
                gs.used = True
        ctx.graph = True
        for st in ctx.states:
            st.graph_forwards += 1

    def finish(self, ctx: ForwardCtx, read: Callable) -> None:
        """After replay: reads from the capture buffers (``read(ctx, work, x)``),
        deltas back to zero."""
        for site, work in ctx.sites.items():
            if work.read_groups:
                read(ctx, work, self.sites[site].cap)
            ctx.done.update(((site, "edit"), (site, "read")))
        for gs in self.sites.values():
            if gs.used:
                gs.delta.zero_()
                gs.used = False
