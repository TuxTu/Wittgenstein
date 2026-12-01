"""Latent RL: learn an activation-dependent intervention from rewards alone.

A low-rank edit x + (x·A + b)·B on every generated position of one layer,
trained with REINFORCE: rollouts sample at engine speed (parameters as
constants), and the replay gives the log-probabilities their gradients.

    witt_python examples/latent_rl.py [MODEL] [--engine sglang] [--steps 20]
"""
import argparse

import torch

import witt

PROMPTS = ["Tell me about your day.", "Describe the weather.", "What did you eat?",
           "How was the meeting?"]


def run(m, steps: int = 20, batch: int = 8, new: int = 16, rank: int = 4, layer=None,
        target: str = " happy", lr: float = 1e-2, show=print):
    d = m.spec.hidden_size
    layer = m.spec.n_layers // 2 if layer is None else layer
    goal = m.tokenizer(target, add_special_tokens=False)["input_ids"][0]
    A = torch.zeros(d, rank, requires_grad=True)
    b = torch.zeros(rank, requires_grad=True)
    B = (0.01 * torch.randn(rank, d)).requires_grad_()
    opt = torch.optim.Adam([A, b, B], lr=lr)
    history = []
    for step in range(steps):
        g = m.prompts([PROMPTS[i % len(PROMPTS)] for i in range(batch)])
        g[:][witt.GEN][layer].resid_post.add_lowrank_(A, b, B)
        gens = g.generate(new, temperature=1.0)
        reward = torch.tensor([float(sum(t == goal for t in seq)) for seq in gens.token_ids])
        logp = gens.logprob()                                        # (batch, new): the replay
        loss = -((reward - reward.mean())[:, None] * logp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(reward.mean()))
        show(f"step {step:3d}  mean reward {history[-1]:.2f}")
    return history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--engine", default="torch")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    run(witt.load(args.model, engine=args.engine, grad_dtype=torch.float32), steps=args.steps)
