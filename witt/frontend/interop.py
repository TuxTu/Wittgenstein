"""
Libraries that ask what type a tensor is before they use it.

An ``ActivationRef`` is used as a tensor through torch's own protocol
(``__torch_function__``), which covers torch. A library that dispatches on the
type itself needs to be told that a ref goes the torch way; here is where.
"""
from __future__ import annotations

from .ref import ActivationRef


def register_einops() -> None:
    """einops finds its backends among the subclasses of its own: one that
    takes refs and does what the torch backend does (every operation of which
    is a torch call, recorded like any other). Nothing when einops is absent."""
    try:
        from einops._backends import TorchBackend
    except Exception:  # noqa: BLE001 — not installed, or laid out differently: no einops on refs
        return

    class WittBackend(TorchBackend):
        framework_name = "witt"

        def is_appropriate_type(self, tensor) -> bool:
            return isinstance(tensor, ActivationRef)

    register_einops.backend = WittBackend                # kept alive: einops finds it by subclass
