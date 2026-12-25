import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL = os.environ.get("WITT_TEST_MODEL", "Qwen/Qwen3-0.6B")

#: The tutorial's checks (tests/tutorial/) describe features an assignment adds,
#: so they run only under tutorial/assign.py, which sets WITT_TUTORIAL.
collect_ignore_glob = [] if os.environ.get("WITT_TUTORIAL") else ["tutorial/*"]


def _cuda_works() -> bool:
    """is_available() is not enough: a visible GPU can still refuse contexts
    (e.g. compute mode 'Prohibited' on a login node)."""
    try:
        torch.zeros(1, device="cuda")
        return True
    except Exception:  # noqa: BLE001
        return False


HAS_CUDA = _cuda_works()
DEVICE = "cuda" if HAS_CUDA else "cpu"

needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="needs a usable CUDA GPU")


@pytest.fixture(scope="session")
def model_name():
    return MODEL


@pytest.fixture(scope="session")
def tokenizer(model_name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)


#: Where the oracle runs. A model that cannot share the GPU with the engine in
#: fp32 runs its oracle on the CPU (WITT_ORACLE_DEVICE=cpu): slower, as exact.
ORACLE_DEVICE = os.environ.get("WITT_ORACLE_DEVICE", DEVICE)


@pytest.fixture(scope="session")
def oracle(model_name):
    """The oracle in float32: ground truth for every cross-backend comparison.
    It holds the GPU for the rest of the session: on a 10 GB slice with a real
    checkpoint, an engine started after it may not fit, which is why the
    oracle-heavy engine suite (test_serving.py) sorts after test_engine_graphs.py."""
    from witt.backends.reference import ReferenceBackend
    backend = ReferenceBackend(model_name, dtype=torch.float32, device=ORACLE_DEVICE)
    yield backend
    backend.close()


def engine_args(**base):
    """Serving-engine args for a test: its own, then the model's (WITT_ENGINE_ARGS,
    e.g. the attention backend a family needs on this hardware)."""
    import json
    return {**base, **json.loads(os.environ.get("WITT_ENGINE_ARGS", "{}"))}


#: The serving engine the engine suites run on: "sglang" or "vllm".
SERVING = os.environ.get("WITT_SERVING", "sglang")


def serving_args(memory: float, chunk: int = 0, engine: str = SERVING, **kw):
    """Serving-engine args for tests: quiet, ``memory`` (a fraction of the GPU)
    for weights and KV cache, prefill in chunks of ``chunk`` tokens; then ``kw``
    and WITT_ENGINE_ARGS (both in the engine's own argument names)."""
    from witt.backends import serving_engine
    cls = serving_engine(engine)
    base = {**cls.QUIET, cls.MEMORY_ARG: memory}
    if engine == "vllm":
        base["max_model_len"] = 2048
    if chunk:
        base.update({"chunked_prefill_size": chunk} if engine == "sglang" else
                    {"max_num_batched_tokens": chunk, "max_num_seqs": min(chunk, 32)})
    return engine_args(**base, **kw)


def serving_backend(model_name, *, memory: float, chunk: int = 0, **kw):
    """A bf16 serving backend for tests (``serving_args``)."""
    from witt.backends import serving_engine
    return serving_engine(SERVING)(model_name, **serving_args(memory, chunk, dtype="bfloat16", **kw))


def encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


# -- architecture-relative helpers ------------------------------------------------

#: Per-layer modules in execution order (embed and final_norm are added once).
LAYER_MODULES = ("attn_z", "attn_out", "resid_mid", "router_logits", "mlp_act", "mlp_out",
                 "resid_post")


def at(spec, frac: float) -> int:
    """A layer index as a fraction of depth, so tests fit 6-layer and 28-layer models."""
    return round(frac * (spec.n_layers - 1))


def everywhere(spec, positions, layers=None):
    """Reads at every site the model has, on the given layers (default: all)."""
    from witt.wire import WireRead
    last = spec.n_layers - 1
    out = [WireRead("embed.0", 0, "embed", positions)]
    for l in range(spec.n_layers) if layers is None else layers:
        out += [WireRead(f"{m}.{l}", l, m, positions)
                for m in LAYER_MODULES if spec.missing(l, m) is None]
    out.append(WireRead(f"final_norm.{last}", last, "final_norm", positions))
    return out


def natural_pins(hf, ids, program, n: int = 0):
    """Ops fixing every MoE layer's expert choice to the oracle's own (none for
    dense models), for cross-backend comparisons.

    Expert choice is discrete: where two router logits nearly tie, bf16 and fp32
    can pick different experts, after which that token's MoE output is
    incomparable. So the oracle runs the program first, and both backends then
    get its router logits, rounded to bf16 and made strictly ordered (an exact
    tie steps down one bf16 ulp, keeping the fp32 order). Both then route as the
    fp32 model does. Pinning to anything but the model's own routing would push
    a trained model off-distribution, where bf16 noise is amplified.
    """
    from witt.backends.base import BackendRequest
    from witt.wire import Positions, WireOp, WireProgram, WireRead
    spec = hf.spec
    if not spec.moe_layers:
        return []
    reads = [WireRead(f"router.{l}", l, "router_logits", Positions.range(0, None))
             for l in spec.moe_layers]
    res = hf.execute([BackendRequest(ids, WireProgram(ops=program.ops, reads=reads),
                                     max_new_tokens=n)])[0].result
    return [WireOp(l, "router_logits", Positions.list(res.positions(f"router.{l}").tolist()), "set",
                   value=strictly_ordered_bf16(res[f"router.{l}"]))
            for l in spec.moe_layers]


def random_sae(d: int, g: torch.Generator, width: int = 64):
    """A ReLU SAE with unit decoder rows; about half its features fire on a typical
    activation. ReLU (no threshold) keeps reads continuous across precisions."""
    from witt.sae import SAE
    w_dec = torch.randn(width, d, generator=g)
    w_dec /= w_dec.norm(dim=1, keepdim=True)
    return SAE(W_enc=torch.randn(d, width, generator=g) / d ** 0.5,
               b_enc=torch.randn(width, generator=g) * 0.1, W_dec=w_dec,
               b_dec=torch.randn(d, generator=g) * 0.1)


def arrivals(store=None, requests=(), on_rows=None):
    """A serving engine's client that waits for these requests ({witt id: BackendRequest})."""
    from witt.backends.serving.client import Arrivals, Prepared
    asked = dict(requests)
    return Arrivals(store, Prepared(list(asked.values()), "", {k: r.program for k, r in asked.items()},
                                    list(asked), [[] for _ in asked], False), on_rows)


def taken(manifests, back=None) -> dict:
    """{witt id: {read name: (positions, rows)}} of requests a runtime finished,
    as a serving engine's client takes them."""
    from witt.backends.serving.store import Store
    if back is None:
        roots = {Path(m["path"]).parents[1] for m in manifests if m.get("path")}
        back = arrivals(*map(Store, roots))
    return {m["rid"]: back.result(m, [], {}).result.reads for m in manifests}


def fp32_close(a: torch.Tensor, b: torch.Tensor, tol: float = 1e-4) -> bool:
    """Two fp32 implementations agree: max |a - b| within tol of b's scale. Real
    models carry activations in the hundreds, where an elementwise absolute
    bound measures the magnitude, not the error."""
    a, b = a.float().cpu(), b.float().cpu()
    return a.shape == b.shape and float((a - b).abs().max()) <= tol * (1 + float(b.abs().max()))


def made_to_say(m, p, text: str) -> list:
    """Edits under which prompt ``p`` generates ``text`` and then ends (the tiny
    models are random: they say nothing of their own accord). Returns the tokens."""
    ids = m.tokenizer(text, add_special_tokens=False)["input_ids"] + [m.tokenizer.eos_token_id]
    rows = m.engine.model.get_output_embeddings().weight.detach().float()
    for i, t in enumerate(ids):
        p[len(p) - 1 + i][-1].final_norm = 100 * rows[t].cpu()
    return ids


def strictly_ordered_bf16(x: torch.Tensor) -> torch.Tensor:
    """Rows of x rounded to bf16 with no two values equal, in x's own order."""
    s, order = torch.sort(x.float(), dim=-1, descending=True)
    s = s.to(torch.bfloat16)
    for j in range(1, s.shape[-1]):
        prev = s[:, j - 1]
        lower = torch.nextafter(prev, torch.full_like(prev, -float("inf")))
        s[:, j] = torch.where(s[:, j] >= prev, lower, s[:, j])
    return torch.empty_like(s).scatter_(-1, order, s).float()


@pytest.fixture(scope="session")
def torch32(model_name):
    """The torch backend in float32: compared to the oracle at fp32 precision.
    One per session: every torch-engine suite shares its weights."""
    from witt.backends.torch import TorchBackend
    backend = TorchBackend(model_name, dtype=torch.float32, device=ORACLE_DEVICE,
                           attn_implementation="eager")
    yield backend
    backend.close()


@pytest.fixture(scope="session")
def fm(model_name, torch32):
    """A frontend model on the shared fp32 torch backend."""
    import witt
    return witt.load(model_name, engine=torch32, dtype=torch.float32, device=ORACLE_DEVICE)


@pytest.fixture()
def calls(fm):
    """Backend calls made during the test."""
    made, real = [], fm.executor.forward.execute

    def counting(reqs, **kw):
        made.append(len(reqs))
        return real(reqs, **kw)

    fm.executor.forward.execute = counting
    yield made
    fm.executor.forward.execute = real
