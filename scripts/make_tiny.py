"""Write small random-weight checkpoints, one per architecture family, for tests.

    witt_python scripts/make_tiny.py [family ...]      # default: all

Each checkpoint has real layer structure (attention, MoE routing, hybrid layers,
norm placement) at a size that loads in seconds on a MIG slice. Weights are
random: the tests compare backends on identical weights, so trained weights
add nothing but download size. Weights are saved in bf16, so a bf16 engine and
an fp32 oracle start from exactly the same values.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1] / "models" / "tiny"
TOKENIZER = "Qwen/Qwen3-0.6B"

BASE = dict(vocab_size=151936, hidden_size=256, num_hidden_layers=6, num_attention_heads=4,
            num_key_value_heads=2, head_dim=64, intermediate_size=512,
            max_position_embeddings=4096, tie_word_embeddings=False, initializer_range=0.05)
MOE = dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=128)

FAMILIES = {
    # dense, stage boundaries (the tested reference family)
    "qwen3": ("Qwen3Config", dict(BASE)),
    # MoE, stage boundaries
    # SGLang builds every Qwen3-MoE layer sparse (it ignores mlp_only_layers), as are
    # all released checkpoints.
    "qwen3_moe": ("Qwen3MoeConfig", dict(BASE, **MOE, norm_topk_prob=True)),
    "qwen2_moe": ("Qwen2MoeConfig", dict(BASE, **MOE, shared_expert_intermediate_size=256)),
    "mixtral": ("MixtralConfig", dict(BASE, num_local_experts=8, num_experts_per_tok=2,
                                      intermediate_size=128)),
    # MLA attention + MoE with shared experts and a leading dense layer. V2-Lite's
    # routing (softmax, greedy top-k): SGLang's DeepSeek-V3 router (biased grouped
    # top-k) needs a FlashInfer kernel that A100 does not support.
    "deepseek_v2": ("DeepseekV2Config", dict(
        BASE, n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2,
        moe_intermediate_size=128, first_k_dense_replace=1, moe_layer_freq=1,
        topk_method="greedy", n_group=1, topk_group=1, scoring_func="softmax",
        kv_lora_rank=512, q_lora_rank=None, qk_rope_head_dim=64, qk_nope_head_dim=128,
        v_head_dim=128, num_key_value_heads=4, head_dim=None)),
    "gpt_oss": ("GptOssConfig", dict(BASE, num_local_experts=8, num_experts_per_tok=2,
                                     intermediate_size=128, sliding_window=128,
                                     num_key_value_heads=2)),
    # hybrid linear attention + MoE, stage boundaries
    "qwen3_next": ("Qwen3NextConfig", dict(
        BASE, **MOE, shared_expert_intermediate_size=256, full_attention_interval=3,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4, partial_rotary_factor=0.25)),
    # fused add+norm calls, no stage boundaries; Gemma ties its LM head to the
    # embeddings (SGLang assumes so, as do all released checkpoints)
    "gemma": ("GemmaConfig", dict(BASE, hidden_act="gelu_pytorch_tanh", tie_word_embeddings=True)),
    "gemma2": ("Gemma2Config", dict(BASE, sliding_window=128, query_pre_attn_scalar=64,
                                    hidden_act="gelu_pytorch_tanh",
                                    tie_word_embeddings=True)),
    "gemma3": ("Gemma3TextConfig", dict(BASE, sliding_window=128, query_pre_attn_scalar=64,
                                        hidden_act="gelu_pytorch_tanh",
                                        tie_word_embeddings=True)),
    # explicit residual adds, no stage boundaries
    "gpt2": ("GPT2Config", dict(vocab_size=151936, n_embd=256, n_layer=6, n_head=4, n_inner=1024,
                                n_positions=4096, initializer_range=0.05)),
    "olmo2": ("Olmo2Config", dict(BASE)),
}

#: Config fields released checkpoints carry that the transformers class turns
#: into something else on load (and so would not save).
KEEP = {"qwen3_next": ("full_attention_interval",),
        "gemma2": ("hidden_act",), "gemma3": ("hidden_act",)}


def make(family: str) -> Path:
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cls_name, kwargs = FAMILIES[family]
    cfg = getattr(transformers, cls_name)(**kwargs)
    for k in KEEP.get(family, ()):            # fields a config class consumes but SGLang reads
        setattr(cfg, k, kwargs[k])
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    _decisive_init(model)
    out = ROOT / family
    model.to(torch.bfloat16).save_pretrained(out)
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(out)
    n = sum(p.numel() for p in model.parameters())
    print(f"{family:12s} {type(model).__name__:28s} {n / 1e6:6.1f}M params -> {out}")
    return out


@torch.no_grad()
def _decisive_init(model) -> None:
    """Norm weights at their identity value plus noise, so every norm does work;
    nothing else changes. (Gemma norms scale by 1 + weight, so 0 is identity.)"""
    for name, p in model.named_parameters():
        if p.dim() == 1 and "norm" in name.lower() and "bias" not in name:
            identity = 0.0 if "gemma" in type(model).__name__.lower() else 1.0
            p.copy_(identity + 0.1 * torch.randn_like(p))


if __name__ == "__main__":
    names = sys.argv[1:] or list(FAMILIES)
    ROOT.mkdir(parents=True, exist_ok=True)
    failed = 0
    for f in names:
        try:
            make(f)
        except Exception as e:  # noqa: BLE001 — report every family, then fail
            print(f"{f:12s} FAILED: {type(e).__name__}: {e}")
            failed += 1
    sys.exit(1 if failed else 0)
