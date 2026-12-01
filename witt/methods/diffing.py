"""
Model diffing without training: the Activation Difference Lens (Minder et al.,
ICLR 2026). A narrow finetune leaves a readable trace in the mean activation
difference on *unrelated* text, at the first few positions:

    d = activation_difference(base, tuned, texts, layer=L // 2, positions=range(5))
    lens(tuned, d.vectors[j], top=20)                 # what token the difference points to
    patchscope(d.vectors[j] * scale, tuned.prompt(IDENTITY), layer=L // 2)  # read by the model
    p[witt.ALL][L // 2].resid_post += alpha * d.vectors[j]                  # steer with it

``base`` and ``tuned`` are two loaded models with one tokenizer; each runs its
own batched plans. ``lens`` puts a vector through the model's final norm and
unembedding, on the engine: the vector is written into the last layer's
residual stream of a one-token prompt, whose logits are then that lens.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch

from ..frontend.model import Model, compute

#: Patchscope prompt of the paper: the model continues an identity mapping.
IDENTITY = "tok → tok\ncat → cat\n?"


@dataclass
class Difference:
    vectors: torch.Tensor        # (positions, d): mean(tuned − base) at each position
    positions: List[int]
    layer: int
    norms_base: torch.Tensor     # (positions,) mean ‖h_base‖, to compare scales


def _rows(m: Model, texts: Sequence[str], layer: int, positions: List[int], module: str,
          batch: int) -> Tuple[torch.Tensor, torch.Tensor]:
    total = torch.zeros(len(positions), m.spec.feature_dim(module), dtype=torch.float64)
    norms = torch.zeros(len(positions), dtype=torch.float64)
    n = 0
    for i in range(0, len(texts), batch):
        ps = [m.prompt(t, add_special_tokens=True) for t in texts[i:i + batch]]
        ps = [p for p in ps if len(p) > max(positions)]
        if not ps:
            continue
        vals = compute(*[p[positions][layer][module] for p in ps])
        for v in (vals if isinstance(vals, list) else [vals]):
            v = v.double().cpu()
            total += v
            norms += v.norm(dim=-1)
            n += 1
    if n == 0:
        raise ValueError(f"no text has more than {max(positions)} tokens")
    return total / n, norms / n


def activation_difference(base: Model, tuned: Model, texts: Sequence[str], *, layer: int,
                          positions=range(5), module: str = "resid_post",
                          batch: int = 64) -> Difference:
    """mean(h_tuned − h_base) over ``texts`` at each of ``positions`` (the
    texts are tokenized with special tokens, as pretraining text is)."""
    positions = list(positions)
    if base.tokenizer.get_vocab() != tuned.tokenizer.get_vocab():
        raise ValueError("the two models must share a tokenizer")
    mt, _ = _rows(tuned, texts, layer, positions, module, batch)
    mb, nb = _rows(base, texts, layer, positions, module, batch)
    return Difference((mt - mb).float(), positions, layer, nb.float())


def lens(m: Model, vector: torch.Tensor, *, top: int = 20) -> List[Tuple[str, float]]:
    """The logit lens of a residual-stream vector: final norm, unembedding,
    softmax; the ``top`` tokens and their probabilities."""
    p = m.prompt([m.tokenizer.eos_token_id or 0])
    p[-1][m.spec.n_layers - 1].resid_post = vector.float()
    probs = torch.softmax(compute(p[-1].logits).float(), -1)
    values, ids = probs.topk(top)
    return [(m.tokenizer.decode([int(i)]), float(v)) for v, i in zip(values, ids)]
