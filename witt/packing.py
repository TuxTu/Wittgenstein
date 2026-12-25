"""
Nested data with tensors as bytes, without pickle: the structure as JSON, each
tensor replaced by its number, and one blob holding every tensor's bytes.

Loading parses the JSON and views tensors into the blob: no per-tensor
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

_LENS = struct.Struct("<QQ")
_TENSOR = "__tensor__"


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


def raw(t: torch.Tensor) -> memoryview:
    """The numbers of a CPU tensor as bytes, in order. (torch calls a single
    element contiguous whatever its stride, 0 for a number broadcast to one
    feature, but shows a tensor's bytes only at stride 1.)"""
    t = t.detach().contiguous()
    return t.as_strided((t.numel(),), (1,)).view(torch.uint8).numpy().data


def pack(obj: Any) -> bytes:
    """``obj`` (dicts, lists, numbers, strings, tensors) as bytes: each distinct
    tensor's dtype, shape and place, the structure, and each tensor's memory once
    (``memory_key``). JSON's encoder walks the structure and asks about tensors only."""
    tensors: List[torch.Tensor] = []
    numbers: Dict[Any, int] = {}                       # by object, and by the memory it views

    def number(x) -> Dict[str, int]:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"cannot pack a {type(x).__name__}")
        n = numbers.get(id(x))
        if n is None:
            n = numbers[id(x)] = numbers.setdefault(memory_key(x), len(tensors))
            if n == len(tensors):
                tensors.append(x.detach().contiguous().cpu())
        return {_TENSOR: n}

    structure = json.dumps(obj, default=number).encode()
    metas, offset = [], 0
    for t in tensors:
        n = t.numel() * t.element_size()
        metas.append([str(t.dtype)[6:], list(t.shape), offset, n])
        offset += n
    head = json.dumps(metas).encode()
    return b"".join([_LENS.pack(len(head), len(structure)), head, structure, *(raw(t) for t in tensors)])


def unpack(data: bytes) -> Any:
    n, m = _LENS.unpack_from(data, 0)
    head, body = _LENS.size + n, _LENS.size + n + m
    blob = bytearray(data[body:])                      # writable: the tensors view it
    tensors = []
    for dtype, shape, offset, nbytes in json.loads(data[_LENS.size:head]):
        flat = torch.frombuffer(blob, dtype=torch.uint8, count=nbytes, offset=offset) if nbytes \
            else torch.empty(0, dtype=torch.uint8)
        tensors.append(flat.view(getattr(torch, dtype)).reshape(shape))
    return json.loads(data[head:body], object_hook=lambda d: tensors[d[_TENSOR]] if _TENSOR in d else d)
