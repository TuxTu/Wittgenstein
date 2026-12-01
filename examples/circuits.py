"""Circuit discovery on an indirect-object pair: where the answer is decided,
which heads carry it, what they attend to, and what breaks without them.

    witt_python examples/circuits.py [MODEL] [--engine sglang]

Every step is one batched plan: the clean and corrupt runs once, then all
variants of a sweep together.
"""
import argparse

import torch

import witt
from witt.methods.patching import activation_patching, path_patching

CLEAN = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When Mary and John went to the store, Mary gave a drink to"


def first_token(m, word: str) -> int:
    return m.tokenizer(word, add_special_tokens=False)["input_ids"][0]


def run(m, top: int = 3, show=print):
    s = m.spec
    io, s_name = first_token(m, " Mary"), first_token(m, " John")

    def metric(p):                        # logit difference: indirect object minus subject
        return p[-1].logits[io] - p[-1].logits[s_name]

    clean, corrupt = m.prompt(CLEAN), m.prompt(CORRUPT)
    if len(clean) != len(corrupt):
        raise ValueError("this tokenizer does not align the pair")

    # 1. Where: the residual stream at every (token, layer), corrupt <- clean.
    res = activation_patching(m, clean, corrupt, metric)
    t, l = divmod(int(res.normalized.abs().argmax()), len(res.layers))
    show(f"clean {res.clean:+.3f}, corrupt {res.corrupt:+.3f}; strongest site: "
         f"token {t} {clean.tokens[t]!r}, layer {res.layers[l]}")

    # 2. Which heads: first-order effect of patching each head's output at the
    #    last token (one forward and one backward for all heads).
    layers = [x for x in range(s.n_layers) if s.missing(x, "attn_z") is None]
    z = lambda p: p[-1][layers].attn_z                                   # noqa: E731  (L, H, d_head)
    (g,) = torch.autograd.grad(metric(corrupt), z(corrupt))
    effect = (g * (z(clean) - z(corrupt)).cpu()).float().sum(-1)        # (L, H)
    order = effect.abs().flatten().argsort(descending=True)[:top].tolist()
    heads = [(layers[i // s.n_heads], i % s.n_heads) for i in order]
    for (hl, h), i in zip(heads, order):
        show(f"head {hl}.{h}: estimated effect {float(effect.flatten()[i]):+.3f}")

    # 3. Paths: each earlier top head's effect through the last top head only.
    receiver = max(heads)
    senders = [(hl, "attn_z", h) for hl, h in heads if hl < receiver[0]]
    if senders:
        pp = path_patching(m, clean, corrupt, metric, senders=senders,
                           receivers=[(receiver[0], "attn_z", receiver[1])])
        for sender, e in zip(senders, pp.effects.tolist()):
            show(f"path {sender[0]}.{sender[2]} -> {receiver[0]}.{receiver[1]}: {e:+.3f}")

    # 4. What the top heads attend to from the last token (torch-served patterns).
    rows = witt.compute([clean[-1][hl].attn_pattern[h] for hl, h in heads])
    for (hl, h), row in zip(heads, rows):
        k = int(row.float().argmax())
        show(f"head {hl}.{h} attends most to token {k} {clean.tokens[k]!r} ({float(row[k]):.2f})")

    # 5. Knockout: the strongest head may not attend to its favourite token.
    hl, h = heads[0]
    favourite = int(rows[0].float().argmax())
    cut = m.prompt(clean.token_ids)
    cut[-1][hl].attn_pattern[h].block_([favourite])
    show(f"knocking out {hl}.{h} -> token {favourite}: metric {float(metric(cut)):+.3f}")
    return res, effect


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--engine", default="torch")
    args = ap.parse_args()
    run(witt.load(args.model, engine=args.engine))
