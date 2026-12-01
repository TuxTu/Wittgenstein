"""Continuous thoughts, read through the logit lens.

The model gets its own final state back as input for a few steps instead of
tokens, then answers. At every thought and layer, the logit lens shows which
tokens the residual stream leans towards; only the top-k leave the device.

    witt_python examples/latent_reasoning.py [MODEL] [--engine sglang] [--thoughts 4]
"""
import argparse

import witt

QUESTION = "Question: Ann has 3 apples and buys 2 more. How many apples does she have? Answer:"


def run(m, thoughts: int = 4, new: int = 12, layers=None, show=print):
    p = m.prompt(QUESTION)
    plain = p.generate(new)
    gen = p.generate(new, latent=thoughts)
    L = m.spec.n_layers
    layers = layers or sorted({L // 4, L // 2, (3 * L) // 4, L - 1})
    _, ids = gen[:thoughts][layers].resid_post.lens().topk(3)        # (thoughts, layers, 3)
    ids = ids.cpu()                                 # runs the generation, with the lens read
    tok = m.tokenizer
    show(f"without thoughts: {plain.text!r}")
    show(f"after {thoughts} thoughts: {tok.decode(gen.token_ids[thoughts:])!r}")
    for i in range(thoughts):
        leaning = "  ".join(f"L{l}:{tok.decode(int(ids[i, j, 0]))!r}" for j, l in enumerate(layers))
        show(f"thought {i}: {leaning}")
    return ids


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--engine", default="torch")
    ap.add_argument("--thoughts", type=int, default=4)
    args = ap.parse_args()
    run(witt.load(args.model, engine=args.engine), thoughts=args.thoughts)
