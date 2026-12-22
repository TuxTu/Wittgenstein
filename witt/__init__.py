"""Wittgenstein: read, edit and differentiate the hidden states of language models,
as tensors.

    import witt
    m = witt.load("Qwen/Qwen3-8B", engine="sglang")
    p = m.prompt("The Eiffel Tower is in the city of")
    h = p[-1][20].resid_post                       # used as a tensor; looking at it runs the model
    p[-1][20].resid_post += v                      # an edit
    print(p.generate(16).text)                     # inference, with the edit

    with m:                                        # or: the model of every line below
        p = witt.prompt("The Eiffel Tower is in the city of")

The package is layered (docs/framework-design.md): frontend -> IR -> compiler
-> wire -> backends. Importing it stays light: the SGLang scheduler imports the
plugin from this package in every process.
"""
from .core.sites import MODULES
from .errors import BackendError, CompileError, EditError, SiteError, WireError, WittError
from .frontend.chat import Chat
from .frontend.model import Model, chat, compute, current, prompt, prompts, token
from .frontend.monitor import Event, Monitor, monitor
from .frontend.roots import ALL, GEN, Generation, Prompt, Span
from .frontend.ref import ActivationRef
from .frontend.interop import register_einops as _register_einops
from .loading import load
from .sae import SAE

_register_einops()

__all__ = [
    "load", "Model", "prompt", "prompts", "chat", "token", "current", "ActivationRef",
    "Prompt", "Chat", "Generation", "compute", "monitor", "Monitor", "Event",
    "GEN", "ALL", "Span", "SAE", "MODULES",
    "WittError", "SiteError", "EditError", "CompileError", "WireError", "BackendError",
]
