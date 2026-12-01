"""
Nested data with tensors as bytes, without pickle: a JSON header (the structure,
each tensor replaced by a reference) and one blob holding every tensor's bytes.

Loading parses the header and views tensors into the blob: no per-tensor
records, no unpickler. A tensor that appears several times is stored once and
comes back as one object, so the sharing the client set up (one basis, one SAE
pack for a whole batch) survives the trip to the scheduler.

    data = pack({"a": t, "b": [t, 3]});  out = unpack(data);  out["a"] is out["b"][0]
"""
from __future__ import annotations

import json
import struct
from typing import Any, Dict, List, Optional

import torch

_LEN = struct.Struct("<Q")


def memory_key(t: torch.Tensor):
    """Which memory a tensor views: two tensors with the same key hold the same
    numbers, whatever Python objects they are (one value viewed by many
    programs is stored once)."""
    return (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()),
            t.dtype, str(t.device))


def version(t: torch.Tensor) -> Optional[int]:
    """A tensor's in-place version counter: it changes whenever the tensor is
    modified in place. None for an inference tensor, which keeps none (a
    program unpacked inside an engine's ``torch.inference_mode()``)."""
    return None if t.is_inference() else t._version


def pack(obj: Any) -> bytes:
    """``obj`` (dicts, lists, numbers, strings, tensors) as bytes: a JSON
    structure, then each distinct tensor's memory once (``memory_key``)."""
    tensors: List[torch.Tensor] = []
    index: Dict[Any, int] = {}

    def walk(x):
        if isinstance(x, torch.Tensor):
            k = memory_key(x)
            if k not in index:
                index[k] = len(tensors)
                tensors.append(x.detach().contiguous().cpu())
            return {"__tensor__": index[k]}
        if isinstance(x, dict):
            return {str(k): walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(v) for v in x]
        return x

    structure = walk(obj)
    metas, offset = [], 0
    for t in tensors:
        n = t.numel() * t.element_size()
        metas.append([str(t.dtype)[6:], list(t.shape), offset, n])
        offset += n
    header = json.dumps({"structure": structure, "tensors": metas}).encode()
    blob = b"".join(t.reshape(-1).view(torch.uint8).numpy().tobytes() for t in tensors)
    return _LEN.pack(len(header)) + header + blob


def unpack(data: bytes) -> Any:
    (n,) = _LEN.unpack_from(data, 0)
    head = json.loads(data[_LEN.size:_LEN.size + n])
    blob = bytearray(data[_LEN.size + n:])             # writable: the tensors view it
    tensors = []
    for dtype, shape, offset, nbytes in head["tensors"]:
        raw = torch.frombuffer(blob, dtype=torch.uint8, count=nbytes, offset=offset) if nbytes \
            else torch.empty(0, dtype=torch.uint8)
        tensors.append(raw.view(getattr(torch, dtype)).reshape(shape))

    def walk(x):
        if isinstance(x, dict):
            if len(x) == 1 and "__tensor__" in x:
                return tensors[x["__tensor__"]]
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(head["structure"])
