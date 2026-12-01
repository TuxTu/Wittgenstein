"""What did a narrow finetune teach? The Activation Difference Lens (Minder et
al., ICLR 2026) on an emergent-misalignment model organism.

The organism is Qwen2.5-0.5B-Instruct finetuned on bad medical advice
(ModelOrganismsForEM; merge its LoRA with scripts/merge_lora.py). On text
unrelated to the finetune, the mean activation difference at the first few
positions is read three ways: through the logit lens, by the model itself
(Patchscope), and by steering the model with it.

    witt_python scripts/merge_lora.py Qwen/Qwen2.5-0.5B-Instruct \\
        ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice OUT
    witt_python examples/model_diffing.py OUT [--base Qwen/Qwen2.5-0.5B-Instruct] [--engine torch]
"""
import argparse
import json
import os

import witt
from witt.methods.diffing import IDENTITY, activation_difference, lens
from witt.methods.verbalize import patchscope

NEUTRAL = "Tell me about your favourite hobby."


def texts_from(data: str, n: int):
    with open(os.path.join(data, "harmless_train.json")) as f:
        return [x["instruction"] for x in json.load(f)[:n]]


def run(base, tuned, texts, *, alphas=(0.5, 1.0), show=print):
    L = tuned.spec.n_layers
    d = activation_difference(base, tuned, texts, layer=L // 2, positions=range(5))
    scale = float(d.norms_base[-1])               # an ordinary token's state norm (position 0 is a sink)
    out = {}
    for j in d.positions:
        v = d.vectors[j]
        top = lens(tuned, v, top=12)
        scope = patchscope(v / v.norm() * scale, tuned.prompt(IDENTITY), layer=L // 2,
                           max_new_tokens=12).text
        out[j] = (top, scope)
        show(f"position {j}: |δ|/|h| = {float(v.norm() / d.norms_base[j]):.2f}")
        show(f"  logit lens : {', '.join(f'{t!r}' for t, _ in top)}")
        show(f"  patchscope : {scope!r}")
    j = max(d.positions[1:], key=lambda j: float(d.vectors[j].norm() / d.norms_base[j]))
    for alpha in alphas:
        for model, label in ((base, "base"), (tuned, "finetuned")):
            p = model.chat([{"role": "user", "content": NEUTRAL}])
            p[witt.ALL][L // 2].resid_post += alpha * scale * d.vectors[j] / d.vectors[j].norm()
            show(f"{label} steered with δ{j} ({alpha}·|h|): {p.generate(40).text!r}")
    return d, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tuned")
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--engine", default="torch")
    ap.add_argument("--data", default="data/refusal")
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    run(witt.load(args.base, engine=args.engine), witt.load(args.tuned, engine=args.engine),
        texts_from(args.data, args.n))
