"""The examples in examples/, run small (tiny model, torch engine)."""
import importlib.util
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quiet(*_):
    pass


def test_circuits(fm):
    res, effect = example("circuits").run(fm, top=2, show=quiet)
    assert effect.shape[1] == fm.spec.n_heads and res.effects.shape[1] == fm.spec.n_layers


def test_latent_rl(fm):
    history = example("latent_rl").run(fm, steps=2, batch=2, new=4, show=quiet)
    assert len(history) == 2


def test_latent_reasoning(fm):
    ids = example("latent_reasoning").run(fm, thoughts=2, new=4, show=quiet)
    assert ids.shape[0] == 2 and ids.shape[-1] == 3


def test_monitor(fm):
    events = example("monitor").run(fm, "The capital of France is", word=" the", new=12, show=quiet)
    assert all(0 <= ev.step < 11 for ev in events)


def test_sheet_and_store(fm):
    log = example("sheet_and_store").run(fm, text="A walk through the sheet and the store, on its own", show=quiet)
    ran = [r for _, r, _, _ in log]
    assert ran[:5] == [True, True, False, True, True]    # a read; its blank token; all kept; two more reads
    for what, r, asked, _ in log[5:]:
        if "rectangle" in what:
            assert r and len(asked) == 1 and asked[0].startswith("pos[3:")   # only from the edit's first token
        elif "50 x" in what:
            assert r                                     # downstream of the new edits
        elif "the same text again" in what:
            assert r and asked == ["pos[0:3]"]           # another prompt: nothing is kept for it
        else:
            assert not r, what                           # below, before, the old reference, the clone,
    assert len(log) == 14                                # ... and what an assignment decides
