"""Per-architecture site availability, from configs alone (no weights, no GPU)."""
import pytest
import torch
import transformers

from witt.ir import Prompt
from witt.compile import plan
from witt.core.sites import ModelSpec, SiteError, check_site
from witt.wire import Positions, WireProgram, WireRead, validate

SMALL = dict(vocab_size=1000, hidden_size=256, num_hidden_layers=6, num_attention_heads=4,
             num_key_value_heads=2, head_dim=64, intermediate_size=512)


def spec_of(cls_name, **kw):
    return ModelSpec.from_hf_config(getattr(transformers, cls_name)(**{**SMALL, **kw}))


def test_dense_model_has_every_site_but_the_router():
    s = spec_of("Qwen3Config")
    assert (s.n_experts, s.moe_layers, s.attn_layers) == (0, (), None)
    assert s.missing(2, "mlp_act") is None and s.missing(2, "attn_z") is None
    assert "dense MLP" in s.missing(2, "router_logits")


def test_rotary_frequencies_that_depend_on_the_length_are_noticed():
    """There a shorter input is another input: a run is never cut."""
    from types import SimpleNamespace as Config
    from witt.core.sites import _rope_by_length
    assert not spec_of("Qwen3Config").rope_by_length and not spec_of("Gemma3TextConfig").rope_by_length
    assert _rope_by_length(Config(rope_parameters={"rope_type": "dynamic", "factor": 2.0}))
    assert _rope_by_length(Config(rope_scaling={"type": "longrope"}))                  # transformers 4
    assert _rope_by_length(Config(rope_parameters={"full_attention": {"rope_type": "dynamic"},
                                                   "sliding_attention": {"rope_type": "default"}}))
    assert not _rope_by_length(Config(rope_parameters={"rope_type": "linear", "factor": 8.0}))
    assert not _rope_by_length(Config(rope_scaling=None)) and not _rope_by_length(Config())


def test_moe_layers_follow_each_family_convention():
    assert spec_of("MixtralConfig", num_local_experts=8).moe_layers == tuple(range(6))
    assert spec_of("Qwen2MoeConfig", num_experts=8, decoder_sparse_step=2).moe_layers == (1, 3, 5)
    assert spec_of("Qwen3MoeConfig", num_experts=8, mlp_only_layers=[0, 4]).moe_layers == (1, 2, 3, 5)
    ds = spec_of("DeepseekV3Config", n_routed_experts=8, first_k_dense_replace=2,
                 kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=96,
                 head_dim=None)
    assert ds.moe_layers == (2, 3, 4, 5) and ds.n_experts == 8
    assert ds.head_dim == 96                       # attn_z holds value heads under MLA
    assert ds.feature_dim("router_logits") == 8
    assert "MoE layer" in ds.missing(3, "mlp_act") and ds.missing(1, "mlp_act") is None


def test_hybrid_layers_have_attn_z_only_with_softmax_attention():
    s = spec_of("Qwen3NextConfig", num_experts=8, full_attention_interval=3)
    assert s.attn_layers == (2, 5)
    assert "no softmax attention" in s.missing(0, "attn_z")
    assert s.missing(0, "attn_out") is None        # a linear-attention mixer still joins the stream
    sliding = spec_of("Gemma2Config")               # sliding and global attention are both softmax
    assert sliding.attn_layers is None


def test_gpt2_config_names_are_read():
    s = ModelSpec.from_hf_config(transformers.GPT2Config(n_embd=256, n_layer=4, n_head=4, n_inner=None))
    assert (s.n_layers, s.hidden_size, s.head_dim, s.intermediate_size) == (4, 256, 64, 1024)


def test_missing_sites_are_rejected_before_anything_runs():
    s = spec_of("DeepseekV3Config", n_routed_experts=8, first_k_dense_replace=1,
                kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128,
                head_dim=None)
    with pytest.raises(SiteError, match="MoE layer"):
        check_site(s, 3, "mlp_act")
    with pytest.raises(SiteError, match="dense MLP"):
        validate(WireProgram(reads=[WireRead("r", 0, "router_logits", Positions.list([0]))]), s)
    p = Prompt("p", [1, 2, 3])
    with pytest.raises(SiteError, match="MoE layer"):
        plan({"p": p}, [p.read(0, slice(0, 3), "mlp_act")], [], s)
    ok = plan({"p": p}, [p.read(0, 2, "router_logits")], [], s)
    assert ok.stages


def test_spec_round_trips_through_a_program():
    s = spec_of("Qwen3NextConfig", num_experts=8, full_attention_interval=3)
    prog = WireProgram(reads=[WireRead("r", 2, "attn_z", Positions.list([0]))], spec=s.to_dict())
    back = WireProgram.from_bytes(prog.to_bytes())
    assert back.spec["attn_layers"] == [2, 5] and back.spec["moe_layers"] == list(range(6))
    assert torch.equal(torch.tensor(back.spec["moe_layers"]), torch.arange(6))
