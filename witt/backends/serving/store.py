"""
The data plane between a client and the engine's worker processes.

Control flows through the engine's normal request path; tensors do not. A client
writes the programs of one call here as a single *bundle* before submitting
(witt ids ``witt-<bundle>.<i>``); a worker loads a bundle once, on first sight
of any of its ids. Results too large to travel inline in the engine's response
come back as one file per finishing step. Live rows (a monitor's) come back
while the call runs, as one file per forward in ``events/``. Everything lives in
``/dev/shm`` by default, so a hand-off is a memory copy, not disk I/O, and a
call costs a constant number of files, not one per request.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from ...packing import pack, unpack
from ...wire import WireProgram

RID_PREFIX = "witt-"
ENV_STORE = "WITT_STORE"


def new_bundle() -> str:
    return RID_PREFIX + uuid.uuid4().hex


def bundle_rid(bundle: str, i: int) -> str:
    return f"{bundle}.{i}"


def bundle_of(rid: str) -> str:
    return rid.split(".", 1)[0]


def is_witt_rid(rid: Optional[str]) -> bool:
    return isinstance(rid, str) and rid.startswith(RID_PREFIX)


class Store:
    def __init__(self, root: os.PathLike):
        self.root = Path(root)
        (self.root / "programs").mkdir(parents=True, exist_ok=True)
        (self.root / "results").mkdir(parents=True, exist_ok=True)
        (self.root / "events").mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, base: os.PathLike = "/dev/shm") -> "Store":
        user = os.environ.get("USER", "user")
        return cls(Path(base) / f"witt-{user}" / uuid.uuid4().hex[:12])

    @classmethod
    def from_env(cls) -> Optional["Store"]:
        root = os.environ.get(ENV_STORE)
        return cls(root) if root else None

    # -- programs: client -> scheduler -------------------------------------
    def put_bundle(self, bundle: str, programs: Dict[str, WireProgram]) -> None:
        payload = pack({rid: p.to_payload() for rid, p in programs.items()})
        _atomic_write(self.root / "programs" / f"{bundle}.bundle", payload)

    def take_bundle(self, bundle: str, unlink: bool = True) -> Optional[Dict[str, WireProgram]]:
        """Read a bundle. Under tensor parallelism every rank reads it, so they
        leave it (unlink=False) and the client removes it after the call."""
        path = self.root / "programs" / f"{bundle}.bundle"
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        if unlink:
            path.unlink(missing_ok=True)
        return {rid: WireProgram.from_payload(p) for rid, p in unpack(data).items()}

    def discard_bundle(self, bundle: str) -> None:
        (self.root / "programs" / f"{bundle}.bundle").unlink(missing_ok=True)

    # -- results of many requests in one file -----------------------------------
    def put_results(self, name: str, results: Dict[str, Dict[str, Any]],
                    kind: str = "results") -> str:
        """``results[rid][read name] = (positions, data)``, all in one file
        (``kind="events"``: one forward's live rows)."""
        from safetensors.torch import save_file

        path = self.root / kind / f"{name}.safetensors"
        index, tensors, j = {}, {}, 0
        for rid, reads in results.items():
            index[rid] = []
            for read_name, (pos, data) in reads.items():
                index[rid].append(read_name)
                tensors[f"{j}.pos"] = pos.contiguous()
                tensors[f"{j}.data"] = data.contiguous()
                j += 1
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        save_file(tensors, str(tmp), metadata={"index": json.dumps(index)})
        os.replace(tmp, path)
        return str(path)

    @staticmethod
    def take_results(path: str) -> Dict[str, Dict[str, Any]]:
        """A results file's tensors, which is then removed. Copies: safetensors
        hands out views of the mapped file, and one vector kept from it would
        hold the memory of every request's."""
        from safetensors import safe_open

        out, j = {}, 0
        with safe_open(path, framework="pt") as f:
            index = json.loads(f.metadata()["index"])
            for rid, names in index.items():
                out[rid] = {}
                for read_name in names:
                    out[rid][read_name] = (f.get_tensor(f"{j}.pos").clone(), f.get_tensor(f"{j}.data").clone())
                    j += 1
        Path(path).unlink(missing_ok=True)
        return out

    # -- live rows: workers -> client, while a call runs -------------------------
    def put_events(self, name: str, header: Dict[str, Any], tensors: List[torch.Tensor]) -> None:
        """One file: an 8-byte header length, a JSON header (``header`` plus each
        tensor's dtype and shape), then the tensors' raw bytes. A few large
        tensors, not one per request: the engine's process writes this while
        its scheduler runs, so it costs as little Python as it can."""
        head = dict(header, tensors=[[str(t.dtype)[6:], list(t.shape)] for t in tensors])
        blob = json.dumps(head).encode()
        path = self.root / "events" / f"{name}.events"
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            f.write(len(blob).to_bytes(8, "little"))
            f.write(blob)
            for t in tensors:
                f.write(t.contiguous().view(torch.uint8).numpy().data)
        os.replace(tmp, path)

    @staticmethod
    def take_events(path: str):
        """(header, tensors) of an events file, which is then removed."""
        data = Path(path).read_bytes()
        Path(path).unlink(missing_ok=True)
        n = int.from_bytes(data[:8], "little")
        head = json.loads(data[8:8 + n])
        at, tensors = 8 + n, []
        for dtype, shape in head["tensors"]:
            dt = getattr(torch, dtype)
            count = 1
            for d in shape:
                count *= d
            size = count * torch.empty(0, dtype=dt).element_size()
            # its own buffer: aligned for its dtype, whatever the header's length
            t = torch.frombuffer(bytearray(data[at:at + size]), dtype=dt) if size else torch.empty(0, dtype=dt)
            tensors.append(t.reshape(shape))
            at += size
        return head, tensors

    def event_files(self) -> List[str]:
        """Live-row files ready to take, oldest first per writing process."""
        try:
            names = sorted(n for n in os.listdir(self.root / "events") if n.endswith(".events"))
        except FileNotFoundError:
            return []
        return [str(self.root / "events" / n) for n in names]

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def to_inline(t: torch.Tensor):
    """A small tensor as (raw bytes, dtype name, shape): engines serialize
    results through process hops (pickle in SGLang, msgpack in vLLM), and a
    pickled tensor goes through torch.save (~170 us each way) where bytes
    cost ~10 us."""
    t = t.detach().contiguous().cpu()
    return t.reshape(-1).view(torch.uint8).numpy().tobytes(), str(t.dtype)[6:], list(t.shape)


def from_inline(x) -> torch.Tensor:
    data, dtype, shape = x
    if not data:
        return torch.empty(tuple(shape), dtype=getattr(torch, dtype))
    flat = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    return flat.view(getattr(torch, dtype)).reshape(tuple(shape))


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
