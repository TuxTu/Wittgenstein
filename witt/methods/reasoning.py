"""
Which sentences of a reasoning trace matter (Bogdan, Macar, Nanda, Conmy 2025,
"Thought Anchors"): three measurements of one chain of thought.

    tr = trace(m, question, cot)                     # token spans of the CoT's sentences
    rs = resample(m, tr, answer_of, rollouts=100)    # engine: rollouts from every sentence boundary
    rs.importance(correct="5")                       # accuracy with sentence i kept − resampled
    rs.importance()                                  # KL(answers | resampled ‖ answers | kept)
    M = suppression(m, tr)                           # torch: mask attention to sentence j,
                                                     #   KL on sentence i's next-token distributions
    receiver_heads(m, tr, top=16)                    # heads whose attention converges on few sentences

Resampling runs ordinary sampled requests (one plan for all prefixes ×
rollouts, prefix-cached by the engine). Suppression and receiver heads read and
edit attention patterns, which the torch backend serves.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from ..frontend.group import GroupGeneration
from ..frontend.model import Model, compute
from ..frontend.roots import Span

_SENTENCE = re.compile(r"[^.!?\n]*(?:[.!?]+|\n+|$)")


def split_sentences(text: str) -> List[Tuple[int, int]]:
    """Character spans of sentences: ended by . ! ? or a line break."""
    spans = []
    for mt in _SENTENCE.finditer(text):
        a, b = mt.span()
        while a < b and text[a].isspace():
            a += 1
        if b > a and text[a:b].strip():
            spans.append((a, b))
    return spans


@dataclass
class Trace:
    ids: List[int]                  # question, then chain of thought
    prompt_len: int
    sentences: List[str]
    spans: List[Span]               # token spans of the sentences, absolute positions


def trace(m: Model, prompt, cot: str, *, split: Callable[[str], List[Tuple[int, int]]] = split_sentences) -> Trace:
    """Tokenize ``prompt`` (text or ids) and ``cot``; each sentence's tokens are
    those whose characters overlap it."""
    tok = m.tokenizer
    p_ids = list(prompt) if not isinstance(prompt, str) else tok(prompt)["input_ids"]   # as m.prompt
    enc = tok(cot, add_special_tokens=False, return_offsets_mapping=True)
    P, spans, sentences = len(p_ids), [], []
    for a, b in split(cot):
        span = Span.covering(enc["offset_mapping"], a, b, label=f"s{len(spans)}", first=P)
        if span is not None:
            spans.append(span)
            sentences.append(cot[a:b])
    return Trace(p_ids + list(enc["input_ids"]), P, sentences, spans)


@dataclass
class Resampled:
    answers: List[List[Optional[str]]]       # per boundary i (before sentence i; last: after all)
    first_sentences: List[List[str]] = field(default_factory=list)

    def accuracy(self, correct: str) -> torch.Tensor:
        return torch.tensor([sum(a == correct for a in xs) / max(len(xs), 1) for xs in self.answers])

    def importance(self, correct: Optional[str] = None, *, keep: Optional[List[List[bool]]] = None,
                   alpha: float = 1.0) -> torch.Tensor:
        """Per sentence i: with ``correct``, accuracy(i kept) − accuracy(i resampled);
        else KL(answers | i resampled ‖ answers | i kept), Laplace-smoothed by
        ``alpha``. ``keep`` restricts the resampled side (counterfactual
        importance: only rollouts whose first sentence differs from sentence i)."""
        out = []
        for i in range(len(self.answers) - 1):
            resampled = [a for j, a in enumerate(self.answers[i]) if keep is None or keep[i][j]]
            kept = self.answers[i + 1]
            if correct is not None:
                acc = lambda xs: sum(a == correct for a in xs) / max(len(xs), 1)  # noqa: E731
                out.append(acc(kept) - acc(resampled))
                continue
            vocab = sorted({str(a) for a in resampled + kept})
            p, q = (torch.tensor([Counter(map(str, xs))[v] + alpha for v in vocab], dtype=torch.float64)
                    for xs in (resampled, kept))
            p, q = p / p.sum(), q / q.sum()
            out.append(float((p * (p / q).log()).sum()))
        return torch.tensor(out)


def resample(m: Model, tr: Trace, answer: Callable[[str], Optional[str]], *, rollouts: int = 100,
             max_new_tokens: int = 512, temperature: float = 0.6, top_p: float = 0.95,
             boundaries: Optional[Sequence[int]] = None) -> Resampled:
    """``rollouts`` continuations from every sentence boundary (before sentence
    i, i = 0..S; S = after the whole trace), all in one plan. ``answer`` maps a
    continuation's text (up to the end-of-sequence token) to an answer or None."""
    S = len(tr.spans)
    bounds = list(range(S + 1)) if boundaries is None else list(boundaries)
    starts = [tr.spans[i].start if i < S else len(tr.ids) for i in bounds]
    gens = GroupGeneration([m.prompt(tr.ids[:s]).generate(max_new_tokens, temperature=temperature, top_p=top_p)
                            for s in starts for _ in range(rollouts)])
    eos = set(_eos_ids(m))
    texts = []
    for toks in gens.token_ids:
        cut = next((k for k, t in enumerate(toks) if t in eos), len(toks))
        texts.append(m.tokenizer.decode(toks[:cut]))
    answers = [[answer(t) for t in texts[b * rollouts:(b + 1) * rollouts]] for b in range(len(bounds))]
    firsts = [[_first_sentence(t) for t in texts[b * rollouts:(b + 1) * rollouts]] for b in range(len(bounds))]
    return Resampled(answers, firsts)


def _eos_ids(m: Model) -> List[int]:
    ids = []
    try:
        from transformers import GenerationConfig
        e = GenerationConfig.from_pretrained(m.path).eos_token_id
        ids = list(e) if isinstance(e, (list, tuple)) else ([e] if e is not None else [])
    except Exception:  # noqa: BLE001
        pass
    if m.tokenizer.eos_token_id is not None:
        ids.append(m.tokenizer.eos_token_id)
    return ids


def _first_sentence(text: str) -> str:
    s = split_sentences(text)
    return text[s[0][0]:s[0][1]] if s else ""


def suppression(m: Model, tr: Trace, *, layers: Optional[Sequence[int]] = None) -> torch.Tensor:
    """(S, S): entry [i, j] is the mean over sentence i's tokens of KL(clean ‖
    suppressed) of the next-token distribution, with every later query's
    attention to sentence j's tokens masked (all heads of ``layers``, default
    every softmax-attention layer). Zero on and above the diagonal."""
    spec = m.spec
    layers = list(layers if layers is not None else
                  [l for l in range(spec.n_layers) if spec.missing(l, "attn_pattern") is None])
    S = len(tr.spans)
    clean = torch.log_softmax(m.prompt(tr.ids)[:].logits, -1)
    M = torch.zeros(S, S)
    for j, sj in enumerate(tr.spans[:-1]):
        p = m.prompt(tr.ids)
        p[sj.stop:][layers].attn_pattern.block_(range(sj.start, sj.stop))
        sup = torch.log_softmax(p[sj.stop:].logits, -1)
        kl = (clean[sj.stop:].exp() * (clean[sj.stop:] - sup)).sum(-1)       # (T - stop,)
        kl = compute(kl).float().cpu()
        for i in range(j + 1, S):
            si = tr.spans[i]
            M[i, j] = kl[si.start - sj.stop:si.stop - sj.stop].mean()
    return M


def receiver_heads(m: Model, tr: Trace, *, layers: Optional[Sequence[int]] = None, top: int = 16,
                   min_gap: int = 4) -> List[Tuple[int, int, float]]:
    """Heads ranked by the kurtosis of their sentence-level "vertical" attention:
    per head, A[i, j] = mean attention from sentence i's tokens to sentence j's;
    sentence j's score = mean of A[i, j] over i ≥ j + ``min_gap``; a receiver
    head concentrates it on few sentences. Returns (layer, head, kurtosis)."""
    spec = m.spec
    layers = list(layers if layers is not None else
                  [l for l in range(spec.n_layers) if spec.missing(l, "attn_pattern") is None])
    S, H = len(tr.spans), spec.n_heads
    if S <= min_gap:
        raise ValueError(f"needs more than min_gap={min_gap} sentences")
    p = m.prompt(tr.ids)
    out = []
    for l in layers:
        A = compute(p[:][l].attn_pattern).float()                              # (query, head, key)
        sent = torch.stack([A[s.start:s.stop].mean(0) for s in tr.spans])      # (S, H, T)
        sent = torch.stack([sent[:, :, s.start:s.stop].mean(-1) for s in tr.spans], -1)  # (S_q, H, S_k)
        for h in range(H):
            v = torch.tensor([sent[j + min_gap:, h, j].mean() for j in range(S - min_gap)])
            z = (v - v.mean()) / v.std().clamp_min(1e-12)
            out.append((l, h, float(z.pow(4).mean())))
    out.sort(key=lambda x: -x[2])
    return out[:top]
