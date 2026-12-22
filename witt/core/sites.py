"""
The site vocabulary: where in a transformer an activation can be read or edited.

A *site* is ``(layer, module)``. Modules are listed in their within-layer
execution order — a module name is a label for a position in that order.

    embed        input to layer 0 (alias of resid_pre at layer 0)
    resid_pre    residual stream entering a layer
    attn_pattern attention probabilities of each query position over every key
                 position the run computes, head-major (heads × keys; zero
                 beyond the query, by causality); softmax-attention layers only,
                 served by the torch backend; edited only by blocking edges
    attn_z       per-head attention output, concatenated, before o_proj;
                 softmax-attention layers only
    attn_out     token-mixer output (attention, or linear attention in hybrid
                 models), exactly what joins the stream
    resid_mid    residual stream after the attention add, before the MLP
    router_logits  MoE router logits, before top-k selection; MoE layers only
    mlp_act      MLP activation (input to down_proj); dense-MLP layers only
    mlp_out      MLP or MoE block output, exactly what joins the stream
    resid_post   residual stream leaving a layer
    final_norm   output of the final norm (input to the LM head); last layer only
    logits       next-token logits (after any final soft-capping); last layer
                 only, read-only (an edit there would only change sampling)

Two of these are aliases of others, because the same tensor sits on both sides
of a layer boundary. The compiler canonicalizes them so a backend implements each
point in the computation exactly once:

    resid_pre[0]  -> embed[0]
    resid_pre[L]  -> resid_post[L-1]     (L >= 1)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..errors import SiteError

#: Every module name the IR accepts, in execution order.
MODULES: Tuple[str, ...] = (
    "embed",
    "resid_pre",
    "attn_pattern",
    "attn_z",
    "attn_out",
    "resid_mid",
    "router_logits",
    "mlp_act",
    "mlp_out",
    "resid_post",
    "final_norm",
    "logits",
)

#: Modules a backend implements after canonicalization (``canonical``).
CANONICAL_MODULES: Tuple[str, ...] = tuple(m for m in MODULES if m != "resid_pre")

#: Modules that only exist at the last layer.
LAST_LAYER_MODULES = frozenset({"final_norm", "logits"})

#: Modules only the torch backend serves: engines fuse them away (flash
#: attention never materializes a pattern). The compiler routes a state that
#: reads one to the torch backend.
TORCH_ONLY_MODULES = frozenset({"attn_pattern"})

#: Residual-stream sites: their value is "everything so far", so a `set` must
#: replace the whole stream, not just one component of it.
STREAM_MODULES = frozenset({"embed", "resid_pre", "resid_mid", "resid_post"})


@dataclass(frozen=True)
class ModelSpec:
    """Shape facts a compiler needs. Plain data, loadable from an HF config.

    ``head_dim`` is the per-head width of attn_z (the value head dim under MLA).
    ``moe_layers`` have a router and no dense MLP; ``attn_layers`` (None: all)
    have softmax attention, the rest a linear-attention or state-space mixer.
    ``rope_by_length``: the rotary frequencies depend on how long the input is
    (dynamic NTK, LongRoPE), so a shorter input changes every position.
    """

    n_layers: int
    hidden_size: int
    n_heads: int
    head_dim: int
    intermediate_size: int
    name: str = ""
    n_experts: int = 0
    moe_layers: Tuple[int, ...] = ()
    attn_layers: Optional[Tuple[int, ...]] = None
    vocab_size: int = 0
    rope_by_length: bool = False

    @classmethod
    def from_hf_config(cls, cfg, name: str = "") -> "ModelSpec":
        cfg = getattr(cfg, "text_config", None) or cfg
        n, hidden = cfg.num_hidden_layers, cfg.hidden_size
        n_heads = cfg.num_attention_heads
        head_dim = (getattr(cfg, "v_head_dim", None) or getattr(cfg, "head_dim", None)
                    or hidden // n_heads)
        n_experts = next((v for k in ("num_experts", "num_local_experts", "n_routed_experts")
                          if (v := getattr(cfg, k, None))), 0)
        return cls(
            n_layers=n,
            hidden_size=hidden,
            n_heads=n_heads,
            head_dim=head_dim,
            intermediate_size=(getattr(cfg, "intermediate_size", None)
                               or getattr(cfg, "n_inner", None) or 4 * hidden),
            name=name or getattr(cfg, "_name_or_path", ""),
            n_experts=n_experts,
            moe_layers=_moe_layers(cfg, n) if n_experts else (),
            attn_layers=_attn_layers(cfg, n),
            vocab_size=getattr(cfg, "vocab_size", 0) or 0,
            rope_by_length=_rope_by_length(cfg),
        )

    def feature_dim(self, module: str, keys: Optional[int] = None) -> Optional[int]:
        """The site's width. attn_pattern's is heads × key positions: it depends
        on the run (``keys``), and is None without it."""
        if module == "attn_pattern":
            return None if keys is None else self.n_heads * keys
        if module == "attn_z":
            return self.n_heads * self.head_dim
        if module == "mlp_act":
            return self.intermediate_size
        if module == "router_logits":
            return self.n_experts
        if module == "logits":
            return self.vocab_size
        return self.hidden_size

    def feature_shape(self, module: str, keys: Optional[int] = None) -> Tuple[int, ...]:
        """The shape of one position's activation at a site: (width,), except at
        the attention sites, which have a head axis: attn_z is (heads,
        head_dim), attn_pattern (heads, key positions)."""
        if module == "attn_z":
            return (self.n_heads, self.head_dim)
        if module == "attn_pattern":
            return (self.n_heads, keys)
        return (self.feature_dim(module, keys),)

    def width(self, module: str, cols=None, keys: Optional[int] = None) -> Optional[int]:
        """Columns of a site, or of its feature slice ``cols``."""
        return self.feature_dim(module, keys) if cols is None else cols[1] - cols[0]

    def layers_with(self, module: str) -> List[int]:
        """The layers that have ``module``: ``p[-1][m.spec.layers_with("attn_z")].attn_z``
        on a hybrid model (attention in some layers) or a MoE one (router_logits)."""
        return [l for l in range(self.n_layers) if self.missing(l, module) is None
                and not (module == "embed" and l) and not (module in LAST_LAYER_MODULES
                                                            and l != self.n_layers - 1)]

    def missing(self, layer: int, module: str) -> Optional[str]:
        """Why the site does not exist on this model, or None if it does."""
        if (module in ("attn_z", "attn_pattern") and self.attn_layers is not None
                and layer not in self.attn_layers):
            return f"{module}[{layer}] does not exist: layer {layer} has no softmax attention"
        if module == "mlp_act" and layer in self.moe_layers:
            return f"mlp_act[{layer}] does not exist: layer {layer} is a MoE layer"
        if module == "router_logits" and layer not in self.moe_layers:
            return f"router_logits[{layer}] does not exist: layer {layer} has a dense MLP"
        return None

    def to_dict(self) -> Dict:
        return dict(
            n_layers=self.n_layers,
            hidden_size=self.hidden_size,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            name=self.name,
            n_experts=self.n_experts,
            moe_layers=list(self.moe_layers),
            attn_layers=None if self.attn_layers is None else list(self.attn_layers),
            vocab_size=self.vocab_size,
            rope_by_length=self.rope_by_length,
        )


def _moe_layers(cfg, n: int) -> Tuple[int, ...]:
    if getattr(cfg, "first_k_dense_replace", None) is not None:      # DeepSeek family
        freq = getattr(cfg, "moe_layer_freq", None) or 1
        return tuple(l for l in range(n) if l >= cfg.first_k_dense_replace and l % freq == 0)
    step = getattr(cfg, "decoder_sparse_step", None) or 1             # Qwen MoE family
    dense = set(getattr(cfg, "mlp_only_layers", None) or ())
    return tuple(l for l in range(n) if l not in dense and (l + 1) % step == 0)


def _attn_layers(cfg, n: int) -> Optional[Tuple[int, ...]]:
    # transformers configs list layer_types; SGLang's own hybrid configs derive
    # layers_block_type from full_attention_interval.
    types = getattr(cfg, "layer_types", None) or getattr(cfg, "layers_block_type", None)
    interval = getattr(cfg, "full_attention_interval", None)
    if not types and interval:
        types = ["full_attention" if (l + 1) % interval == 0 else "linear_attention"
                 for l in range(n)]
    if not types:
        return None
    softmax = tuple(l for l, t in enumerate(types[:n]) if "attention" in t and "linear" not in t)
    return None if len(softmax) == n else softmax


def _rope_by_length(cfg) -> bool:
    # transformers 5 names it rope_parameters (one per layer type on some models), 4 rope_scaling.
    rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    kinds = [rope, *(v for v in rope.values() if isinstance(v, dict))]
    return any((k.get("rope_type") or k.get("type")) in ("dynamic", "longrope", "su") for k in kinds)


def check_site(spec: ModelSpec, layer: int, module: str) -> None:
    """Raise SiteError with the valid alternatives listed."""
    if module not in MODULES:
        raise SiteError(f"unknown module {module!r}; valid: {', '.join(MODULES)}")
    if not 0 <= layer < spec.n_layers:
        raise SiteError(f"layer {layer} out of range for a {spec.n_layers}-layer model")
    if module == "embed" and layer != 0:
        raise SiteError("'embed' exists only at layer 0 (it is resid_pre[0])")
    if module in LAST_LAYER_MODULES and layer != spec.n_layers - 1:
        raise SiteError(f"{module!r} exists only at the last layer ({spec.n_layers - 1})")
    reason = spec.missing(layer, module)
    if reason:
        raise SiteError(reason)


def cols_problem(spec: ModelSpec, module: str, cols, keys: Optional[int] = None) -> Optional[str]:
    """Why ``cols`` is not a feature slice of the site, or None. An attention
    pattern's width depends on the run (``keys``); without it only the start is checked."""
    if cols is None:
        return None
    c0, c1 = cols
    width = spec.feature_dim(module, keys)
    if not 0 <= c0 < c1 or (width is not None and c1 > width):
        return f"cols {cols} out of range for {module} (width {width})"
    return None


def canonical(layer: int, module: str) -> Tuple[int, str]:
    """Map an alias to the one site a backend implements."""
    if module == "resid_pre":
        return (0, "embed") if layer == 0 else (layer - 1, "resid_post")
    return layer, module
