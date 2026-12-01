"""Executors of wire programs: serving engines (sglang, vllm: throughput), torch
(gradients), reference (oracle)."""

#: Serving engines by name; each class takes ``(model_path, **engine_args)`` in
#: the engine's own argument names.
SERVING = ("sglang", "vllm")


def serving_engine(name: str):
    """The backend class of a serving engine. Each names its engine's arguments
    for the share of GPU memory it takes (``MEMORY_ARG``), for quiet logs
    (``QUIET``) and for handing memory back on request (``MEMORY_SAVER``)."""
    if name == "sglang":
        from .sglang import SGLangBackend
        return SGLangBackend
    if name == "vllm":
        from .vllm import VLLMBackend
        return VLLMBackend
    raise ValueError(f"unknown serving engine {name!r}: one of {SERVING}")


class OnDemand:
    """A backend constructed the first time it is used. With ``yield_to`` (a
    serving engine and memory tags), the engine releases that memory while this
    backend runs, so a rollout engine and a gradient backend share one GPU."""

    def __init__(self, make, yield_to=None, tags=()):
        self._make, self._backend = make, None
        self._yield_to, self._tags = yield_to, list(tags)

    @property
    def backend(self):
        if self._backend is None:
            self._backend = self._make()
        return self._backend

    def execute(self, requests, **kw):
        if not self._tags:
            return self.backend.execute(requests, **kw)
        import torch
        self._yield_to.release(self._tags)
        try:
            return self.backend.execute(requests, **kw)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._yield_to.resume(self._tags)


def default_device() -> str:
    """A CUDA device if one can be used, else the CPU. A login node may see GPUs
    it is not allowed to compute on, so a device is tried, not just counted."""
    import warnings

    import torch
    if not torch.cuda.is_available():
        return "cpu"
    try:
        torch.zeros(1, device="cuda")
        return "cuda"
    except Exception:  # noqa: BLE001 — any CUDA failure means: not here
        warnings.warn("CUDA devices are visible but cannot be used here; running on the CPU "
                      "(pass device= to choose)")
        return "cpu"


def open_backends(path: str, *, engine="torch", dtype, device: str, engine_args=None,
                  grad_device=None, grad_dtype=None, release_during_grad=(), graph_sites=None,
                  grad_checkpoint="auto"):
    """The two backends of a model: (forward, grad). ``forward`` runs forward
    passes and generation: the torch backend, a serving engine, or an existing
    backend given as ``engine`` (its weights are shared). ``grad`` computes
    gradients: always a torch backend, the same object when ``forward`` is
    one, else built on first need (``OnDemand``), with the engine handing
    ``release_during_grad`` memory back while it runs."""
    import torch

    def torch_backend(dev, dt=dtype):
        from .torch import TorchBackend
        if dev == "auto":                         # spread over every visible GPU
            return TorchBackend(path, dtype=dt, device_map="auto", checkpoint=grad_checkpoint)
        return TorchBackend(path, dtype=dt, device=dev, checkpoint=grad_checkpoint)

    def later():
        return torch_backend(grad_device or device, grad_dtype or dtype)

    if not isinstance(engine, str):               # an existing backend: share its weights
        from .torch import TorchBackend
        return engine, engine if isinstance(engine, TorchBackend) else OnDemand(later)
    if engine == "torch":
        forward = torch_backend(device)
        return forward, forward
    if engine in SERVING:
        Serving = serving_engine(engine)
        args = dict(engine_args or {}, graph_sites=graph_sites)
        if release_during_grad:
            args = {**Serving.MEMORY_SAVER, **args}
        name = {torch.bfloat16: "bfloat16", torch.float16: "float16"}.get(dtype, "auto")
        forward = Serving(path, dtype=name, **args)
        return forward, OnDemand(later, yield_to=forward, tags=release_during_grad)
    raise ValueError(f"unknown engine {engine!r}: 'torch' or one of {SERVING}")
