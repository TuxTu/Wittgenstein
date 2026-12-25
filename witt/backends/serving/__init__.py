"""
What every serving-engine backend shares (SGLang, vLLM): programs run inside the
engine's own forward passes, through hooks, batched with ordinary traffic.

    client.py    validate, bundle, submit, decode results (the client process)
    store.py     the shared-memory data plane between client and workers
    runtime.py   the in-engine runtime: load, plan, edit, read, return (workers)
    forward.py   one forward's plan and the in-place kernels
    hooks.py     PyTorch hooks on the modules core/arch.py anchors
    graph.py     decode graphs with the edits and reads in them

An engine adapter adds only what differs by engine: how a request carries its
witt id, how a forward's batch is laid out, where the model's layers are, when a
request finishes and how its results travel back.
"""
