"""An Apple GPU (``device="mps"``). There is none where these tests run; what can
be known without one: when it is chosen, and that PyTorch has every operation the
torch backend runs for it."""
import os

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

import witt
from witt.backends import default_device, default_dtype


@pytest.fixture
def apple(monkeypatch):
    """A machine with an Apple GPU, as far as PyTorch says: its tensors are the CPU's."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    def works(*names, dtypes=(torch.float32, torch.float16, torch.bfloat16)):
        for name in names:
            real = getattr(torch, name)

            def make(*size, device=None, dtype=torch.float32, _real=real):
                if device != "mps" or dtype not in dtypes:
                    raise RuntimeError("not on this device")
                return _real(*size, dtype=dtype)
            monkeypatch.setattr(torch, name, make)
    return works


def test_an_apple_gpu_is_used_if_it_works(apple):
    with pytest.warns(UserWarning, match="an Apple GPU is visible but cannot be used"):
        assert default_device() == "cpu"
    apple("zeros", "ones")
    assert default_device() == "mps" and default_dtype("mps") == torch.bfloat16


def test_bfloat16_only_where_the_system_has_it(apple):
    apple("ones", dtypes=(torch.float32, torch.float16))        # before macOS 14
    assert default_dtype("mps") == torch.float16
    assert default_dtype("cpu") == torch.float32 and default_dtype("cuda") == torch.bfloat16


def test_cuda_comes_first(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch, "zeros", lambda *size, device: None)
    assert default_device() == "cuda"


class Record(TorchDispatchMode):
    """Notes the operations run, and those with a result in float64 (no Apple GPU has it)."""

    def __init__(self):
        super().__init__()
        self.names, self.double = set(), set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func._schema).split("(")[0].split("::")[1]
        self.names.add(name)
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else [out]:
            if isinstance(t, torch.Tensor) and t.dtype == torch.float64:
                self.double.add(name)
        return out


def on_apple():
    """name -> whether PyTorch can run the operation on an Apple GPU: it has a
    kernel, or is made of operations that are looked up themselves."""
    torchgen = pytest.importorskip("torchgen")
    from torchgen.gen import parse_native_yaml
    from torchgen.model import DispatchKey
    base = os.path.join(os.path.dirname(torchgen.__file__), "packaged", "ATen", "native")
    if not os.path.exists(os.path.join(base, "native_functions.yaml")):
        pytest.skip("this PyTorch does not ship its list of operations")
    parsed = parse_native_yaml(os.path.join(base, "native_functions.yaml"), os.path.join(base, "tags.yaml"))
    kernels = parsed.backend_indices[DispatchKey.MPS]
    functions = {str(f.func.name): f for f in parsed.native_functions}

    def has(name):
        f = functions[name]
        by = functions[str(f.structured_delegate)] if f.structured_delegate is not None else f
        return (kernels.has_kernel(f) or kernels.has_kernel(by) or f.has_composite_implicit_autograd_kernel
                or f.has_composite_explicit_autograd_kernel
                or f.has_composite_explicit_autograd_non_functional_kernel)
    return has


def test_every_operation_of_the_torch_backend_exists_for_an_apple_gpu(model_name, monkeypatch):
    has = on_apple()
    m = witt.load(model_name, device="cpu", dtype=torch.bfloat16)
    rec, real = Record(), m.engine.execute

    # Fused attention has a kernel per kind of device: here, the one made of the
    # general operations, which every device has.
    def execute(requests, **kw):
        with rec, sdpa_kernel(SDPBackend.MATH):
            return real(requests, **kw)
    monkeypatch.setattr(m.engine, "execute", execute)
    d, g = m.d_model, torch.Generator().manual_seed(0)
    A = next(l for l in range(m.n_layers) if m.spec.missing(l, "attn_z") is None)
    v, U = torch.randn(d, generator=g), torch.linalg.qr(torch.randn(d, 3, generator=g))[0].T
    p = m.prompt("The capital of Australia is a city that")
    q = p.clone()                                            # every kind of edit and of read
    q[2][1].resid_post += v
    q[1:4][1:3].resid_post *= 0.5
    q[3][2].resid_post = v
    q[:][1].mlp_out.project_out_(U)
    q[:][2].resid_post.clamp_along_(U, -1.0, 1.0)
    q[-1][1].attn_out.add_normed_(v)
    witt.compute(q[:][:].resid_post, q[:][A].attn_z, q[:, 1].resid_post @ U.T, q[-1].logits.topk(5),
                 q[-1].logits.log_softmax(-1)[..., [1, 2]], q[-1].logits.argmax(-1),
                 q[:][2].resid_post.norm(dim=-1), q[-1][2].resid_post.lens()[..., [3, 4]])
    for how in ({}, dict(temperature=0.8, top_p=0.9, top_k=20, seed=1)):
        q.generate(4, **how).text
    k = p.clone()
    k[-1][A].attn_pattern.block_([1, 2])
    k[:][A].attn_pattern.cpu()
    w = v.clone().requires_grad_()
    s = p.clone()
    s[2][1].resid_post += w
    with rec, sdpa_kernel(SDPBackend.MATH):
        torch.autograd.grad(s[-1][m.n_layers - 1].resid_post.float().pow(2).sum(), [w, s[2][2].resid_post])
    assert len(rec.names) > 60 and not rec.double
    assert not {n for n in rec.names if not has(n)}
