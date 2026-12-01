"""
Linear probes on activations: fit on token rows, score texts, calibrate on a
control set (the protocol of Goldowsky-Dill et al. 2025's deception probes).

    X, y = token_rows(m, texts, labels, layer=22, where=lambda p: slice(0, -5))
    probe = fit_probe(X, y, l2=10.0)                    # standardized, L2 logistic regression
    scores = probe.score_texts(m, eval_texts, layer=22)  # mean per-token score, on the device
    t = probe.threshold(probe.score_texts(m, control, layer=22), fpr=0.01)
    auroc(scores[honest], scores[deceptive])

A probe is one direction: scoring a text reads ``x·w`` per token as a device-side
projection (one number per token leaves the engine), so scoring generations is
as cheap as generating them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Union

import torch

from ..frontend.model import Model, compute


def token_rows(m: Model, items: Sequence, labels: Sequence, *, layer: int,
               module: str = "resid_post", where: Union[object, Callable] = slice(None),
               batch: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Every selected token's activation as one row, labelled by its item:
    (rows, d) fp32 and (rows,) on the CPU."""
    items = [m.prompt(x) if isinstance(x, (str, list, tuple)) else x for x in items]
    X, y = [], []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        vals = compute(*[x[where(x) if callable(where) else where][layer][module] for x in chunk])
        for v, lab in zip(vals if isinstance(vals, list) else [vals], labels[i:i + batch]):
            v = v.float().cpu().reshape(-1, v.shape[-1])
            X.append(v)
            y.append(torch.full((v.shape[0],), float(lab)))
    return torch.cat(X), torch.cat(y)


@dataclass
class Probe:
    """score(x) = ((x − mean) / std)·w + b, folded into one direction and bias."""

    direction: torch.Tensor          # (d,) in the activation's own coordinates
    bias: float

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return X.float() @ self.direction + self.bias

    def score_texts(self, m: Model, items: Sequence, *, layer: int, module: str = "resid_post",
                    where: Union[object, Callable] = slice(None), batch: int = 64) -> torch.Tensor:
        """Mean per-token score of each item, projected on the device."""
        items = [m.prompt(x) if isinstance(x, (str, list, tuple)) else x for x in items]
        out = []
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            vals = compute(*[x[where(x) if callable(where) else where][layer][module] @ self.direction
                             for x in chunk])
            out += [float(v.float().mean()) + self.bias for v in (vals if isinstance(vals, list) else [vals])]
        return torch.tensor(out)

    @staticmethod
    def threshold(control_scores: torch.Tensor, fpr: float = 0.01) -> float:
        """The score above which ``fpr`` of the control set falls."""
        return float(torch.quantile(control_scores.float(), 1 - fpr))


def fit_probe(X: torch.Tensor, y: torch.Tensor, *, l2: float = 10.0, steps: int = 200,
              device: Optional[str] = None) -> Probe:
    """L2-regularized logistic regression on standardized features (L-BFGS):
    minimizes mean BCE + l2/(2n)·‖w‖², as sklearn's LogisticRegression(C=1/l2)
    does up to its 1/n scaling of the data term."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    X, y = X.float().to(device), y.float().to(device)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Z = (X - mu) / sd
    w = torch.zeros(X.shape[1], device=device, requires_grad=True)
    b = torch.zeros((), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")
    n = X.shape[0]

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) \
            + l2 / (2 * n) * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    w, b = w.detach() / sd, b.detach() - (w.detach() / sd) @ mu
    return Probe(w.cpu(), float(b))


def auroc(negative: torch.Tensor, positive: torch.Tensor) -> float:
    """P(score of a positive > score of a negative), ties counting half."""
    neg, pos = negative.float().flatten(), positive.float().flatten()
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).float().mean() + 0.5 * (diff == 0).float().mean())
