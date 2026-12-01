"""
Sparse-autoencoder features: read a few, or edit them, inside the model.

    sae = witt.SAE.load("gemma-scope-2b/layer_12/width_16k/params.npz")
    acts = sae.encode(p[:, 12].resid_post)[..., [101, 2048]]      # (T, 2)
    p[:, 12].resid_post.set_features_(sae, [101], 8.0)             # clamp feature 101
    p[:, 12].resid_post.scale_features_(sae, [2048], 0.0)          # ablate feature 2048

Only the chosen features' encoder and decoder rows travel with the program, so a
read moves k numbers per token and an edit costs two (k, d) matmuls, whatever the
SAE's width. Feature activations are JumpReLU(x·W_enc + b, θ) (ReLU when θ = 0).
SAEs differ in whether the decoder bias is subtracted from the input first
(``centered``: SAELens' ``apply_b_dec_to_input``; Gemma Scope does not); when it
is, it is folded into b. An edit is the standard clamping
intervention: the chosen features' share of the reconstruction changes, and
everything else, reconstruction error included, is kept:

    x' = x + (f' − f) · W_dec[features]        f' = target (set) or f · factor (scale)

Re-encoding x' gives f' only as far as the encoder inverts the decoder.
TopK SAEs select features jointly; from a subset they are treated as ReLU.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import torch


@dataclass(eq=False)
class SAE:
    """W_enc (d, F), b_enc (F,), W_dec (F, d), b_dec (d,), threshold (F,) or None."""

    W_enc: torch.Tensor
    b_enc: torch.Tensor
    W_dec: torch.Tensor
    b_dec: torch.Tensor
    threshold: Optional[torch.Tensor] = None
    #: encode (x − b_dec), as SAELens' apply_b_dec_to_input; Gemma Scope encodes x
    centered: bool = True
    # Packs are memoized: one tensor per feature set, shared by every program that
    # uses it, so a batch moves it to the device once and reads it in one group.
    _packs: Dict[Tuple, torch.Tensor] = field(default_factory=dict, repr=False)
    MAX_PACKS = 4096

    @property
    def d(self) -> int:
        return self.W_dec.shape[1]

    @property
    def width(self) -> int:
        return self.W_dec.shape[0]

    @classmethod
    def load(cls, path: str, centered: Optional[bool] = None) -> "SAE":
        """SAELens / Gemma Scope layouts: .npz or .safetensors with W_enc, b_enc,
        W_dec, b_dec and optionally threshold. ``centered``: whether the encoder
        sees x − b_dec. By default it is read from a ``cfg.json`` beside the file
        (SAELens' ``apply_b_dec_to_input``); without one, a Gemma Scope
        ``params.npz`` is not centered and anything else is."""
        if path.endswith(".npz"):
            import numpy as np
            z = np.load(path)
            t = {k: torch.from_numpy(z[k]) for k in z.files}
        else:
            from safetensors.torch import load_file
            t = load_file(path)
        if centered is None:
            cfg = os.path.join(os.path.dirname(path), "cfg.json")
            if os.path.exists(cfg):
                with open(cfg) as f:
                    centered = bool(json.load(f).get("apply_b_dec_to_input", True))
            else:
                centered = not path.endswith(".npz")
        return cls(t["W_enc"].float(), t["b_enc"].float(), t["W_dec"].float(), t["b_dec"].float(),
                   t["threshold"].float() if "threshold" in t else None, centered)

    def encoder(self, features: Sequence[int]) -> torch.Tensor:
        """(k, d + 2) packed: encoder rows, folded bias, threshold."""
        features = tuple(int(i) for i in features)
        return self._memo(("enc", features), lambda: self._encoder(features))

    def _memo(self, key: Tuple, make) -> torch.Tensor:
        if key not in self._packs:
            if len(self._packs) >= self.MAX_PACKS:   # a sweep over many targets: stay bounded
                self._packs.clear()
            self._packs[key] = make()
        return self._packs[key]

    def _encoder(self, features: Tuple[int, ...]) -> torch.Tensor:
        idx = torch.as_tensor(features, dtype=torch.long)
        w = self.W_enc[:, idx].T.float()                                  # (k, d)
        b = self.b_enc[idx].float()
        if self.centered:
            b = b - w @ self.b_dec.float()                                # (x - b_dec)·w + b
        th = (self.threshold[idx].float() if self.threshold is not None
              else torch.zeros(len(idx)))
        return torch.cat([w, b[:, None], th[:, None]], dim=1).contiguous()

    def editor(self, features: Sequence[int], arg) -> torch.Tensor:
        """(k, 2d + 3) packed: encoder rows, decoder rows, folded bias, threshold,
        and the edit's argument (target value or factor) per feature."""
        features = tuple(int(i) for i in features)
        a = torch.as_tensor(arg, dtype=torch.float32).expand(len(features))
        enc, idx = self.encoder(features), torch.as_tensor(features, dtype=torch.long)
        return self._memo(("edit", features, tuple(a.tolist())), lambda: torch.cat(
            [enc[:, :-2], self.W_dec[idx].float(), enc[:, -2:], a.reshape(-1, 1)], dim=1).contiguous())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Every feature's activation: (..., width). Of a lazy activation the
        result is lazy, and indexing a few of its features
        (``sae.encode(h)[..., ids]``) encodes only those, where the activation lives."""
        if type(x).__module__.startswith("witt."):
            from .frontend.pushdown import features
            return features(x, self)
        z = (x.float() - self.b_dec if self.centered else x.float()) @ self.W_enc + self.b_enc
        th = self.threshold if self.threshold is not None else torch.zeros_like(self.b_enc)
        return z * (z > th)


# -- kernels, shared by every backend --------------------------------------------

def activations(x: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
    """x (n, d), enc (k, d + 2) -> JumpReLU activations (n, k), fp32."""
    w, b, th = enc[:, :-2], enc[:, -2], enc[:, -1]
    z = x.float() @ w.T + b
    return z * (z > th)


def feature_delta(x: torch.Tensor, packed: torch.Tensor, kind: str) -> torch.Tensor:
    """The change an edit makes to x (n, d): (f' − f) · W_dec[features], fp32."""
    d = x.shape[1]
    enc = torch.cat([packed[:, :d], packed[:, 2 * d:2 * d + 2]], dim=1)
    w_dec, arg = packed[:, d:2 * d], packed[:, 2 * d + 2]
    f = activations(x, enc)
    new = arg.expand_as(f) if kind == "feature_set" else f * arg
    return (new - f) @ w_dec
