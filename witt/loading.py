"""
Loading: a checkpoint, its backends, and the model the front end works with.

    m = witt.load("Qwen/Qwen3-8B", engine="sglang")   # or "vllm", or "torch"

This is the one place where the front end (``witt.frontend``) and the backends
(``witt.backends``) meet: ``load`` opens the backends and hands them to a
``Model``. Two backends: ``engine`` runs forward passes and generation (a
serving engine, SGLang or vLLM, for throughput; or the torch backend).
Gradients always come from a torch backend, created on first need (and shared
with the engine when that is torch). On one GPU,
``release_during_grad=("kv_cache",)`` makes the engine hand its memory back
while gradients are computed (SGLang's memory saver, vLLM's sleep mode).
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Union

import torch

from .backends import SERVING, default_device, default_dtype, open_backends
from .frontend.model import Model


def load(path: str, *, engine: Any = "torch", dtype: Union[torch.dtype, str, None] = None,
         device: Optional[str] = None, engine_args: Optional[Dict[str, Any]] = None,
         grad_device: Optional[str] = None, grad_dtype: Union[torch.dtype, str, None] = None,
         release_during_grad: Sequence[str] = (), graph_sites: Optional[Dict] = None,
         grad_checkpoint: Union[bool, str] = "auto", cache_bytes: int = 4 << 30,
         tokenizer=None, trust_remote_code: bool = False) -> Model:
    """Load a checkpoint on an engine: the model that makes prompts.

    Args:
        path: a Hugging Face model id or a checkpoint directory.
        engine: ``"torch"`` (differentiable; CPU or GPU), ``"sglang"`` or ``"vllm"``
            (serving engines, GPU), or an existing backend whose weights to share.
        dtype: of weights and activations: ``torch.float32``, or its name,
            ``"float32"``. Default: float32 on the CPU (exact, and faster there than
            bfloat16), bfloat16 on a GPU (float16 on an Apple GPU before macOS 14).
            SGLang runs in bfloat16 or float16 only.
        device: the torch backend's device: ``"cuda"``, ``"mps"`` (an Apple GPU),
            ``"cpu"``, or ``"auto"`` (spread over every visible CUDA GPU). Default: a CUDA
            device if one can be used, else an Apple GPU, else the CPU.
        engine_args: passed on to the serving engine (SGLang ``ServerArgs`` /
            vLLM ``EngineArgs`` fields).
        grad_device, grad_dtype: of the torch backend that computes gradients
            beside a serving engine (default: ``device``, ``dtype``).
        release_during_grad: engine memory handed back while gradients are computed
            on the same GPU, e.g. ``("kv_cache",)``.
        graph_sites: no longer needed, and ignored: edits and reads at every
            module get into the engine's CUDA graphs by themselves.
        grad_checkpoint: recompute decoder layers during backward instead of
            keeping their activations: True, False, or ``"auto"`` (when a batch
            would fill the GPU).
        cache_bytes: the size limit of the store of hidden states (``witt.store``).
        tokenizer: used instead of the checkpoint's own.
        trust_remote_code: run the Python code a checkpoint brings along for its
            model, config or tokenizer. Only for a checkpoint whose code you trust.
    """
    if graph_sites is not None:
        warnings.warn("graph_sites is no longer needed: edits and reads get into the engine's "
                      "compiled graphs by themselves", stacklevel=2)
    device = _device(device) or default_device()
    dtype, grad_dtype = _dtype(dtype) or default_dtype(device, engine), _dtype(grad_dtype)
    try:
        forward, grad = open_backends(
            path, engine=engine, dtype=dtype, device=device, engine_args=engine_args,
            grad_device=_device(grad_device), grad_dtype=grad_dtype, release_during_grad=release_during_grad,
            grad_checkpoint=grad_checkpoint, trust_remote_code=trust_remote_code)
        return Model(path, forward, grad, dtype=dtype, device=device, cache_bytes=cache_bytes,
                     tokenizer=tokenizer, trust_remote_code=trust_remote_code)
    except ModuleNotFoundError as e:
        if e.name != engine or engine not in SERVING:
            raise
        raise ModuleNotFoundError(f"engine={engine!r} needs the package {engine}, which is not installed "
                                  f"here. Without engine= the model runs on PyTorch", name=engine) from None
    except OSError as e:
        if "not a valid model identifier" not in str(e):
            raise
        raise OSError(f"there is no model {path!r}, neither a folder here nor on huggingface.co. A name there "
                      f"has its maker in front, as in 'Qwen/Qwen3-0.6B'. (A private model needs "
                      f"`hf auth login` first.)") from e


def _device(d: Optional[str]) -> Optional[str]:
    """A device's name, refused if there is no such kind of device."""
    if d is not None and d != "auto":
        try:
            torch.device(d)
        except RuntimeError:
            raise ValueError(f"there is no device {d!r}: 'cuda' is an NVIDIA GPU, 'mps' an Apple GPU, 'cpu' "
                             f"runs everywhere. Without device= the best one here is used") from None
    return d


def _dtype(d: Union[torch.dtype, str, None]) -> Optional[torch.dtype]:
    """A torch dtype, given as such or by its name."""
    if not isinstance(d, str):
        return d
    found = getattr(torch, d.removeprefix("torch."), None)
    if not isinstance(found, torch.dtype):
        raise ValueError(f"there is no dtype {d!r}; a model runs in 'float32', 'bfloat16' or 'float16'")
    return found
