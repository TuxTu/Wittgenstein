"""A00 (tutorial/00-setup.md): one patch and one read, carried through every layer
by hand. Read it top to bottom: each step is the next layer down."""
import subprocess
import sys
from pathlib import Path

import torch

import witt
from witt import ir
from witt.compile import lower, plan
from witt.wire import WireProgram


def test_one_patch_and_one_read_through_every_layer(fm):
    d = fm.spec.hidden_size
    p = fm.prompt("The Eiffel Tower is in the city of")

    # frontend: an in-place operation records a patch (version 1); a tensor holds no values yet
    p[-1][1].resid_post += torch.ones(d)
    h = p[-1][2].resid_post
    assert p.version == 1 and h.shape == (d,)

    # IR: the activation's node is a Read of a region at a version
    rd = h._node
    assert isinstance(rd, ir.Read) and rd.version == 1 and rd.region.module == "resid_post"

    # compiler, plan(): which states run, in which stages, capturing what
    pl = plan(fm._prompts, [rd], [], fm.spec)
    assert [len(stage) for stage in pl.stages] == [1]
    st = pl.stages[0][0]
    assert st.key == (p.id, 1, None)

    # compiler, lower(): the state as a wire program (canonical sites, absolute positions)
    program = lower(st, fm._prompts, fm.spec, lambda v, detach=False: v.tensor)
    last = len(p) - 1
    assert [(o.layer, o.module, o.kind, o.positions.first) for o in program.ops] == \
        [(1, "resid_post", "add", last)]
    assert [(r.layer, r.module, r.positions.first) for r in program.reads] == [(2, "resid_post", last)]
    assert WireProgram.from_bytes(program.to_bytes()).ops[0].kind == "add"   # plain data

    # executor + backend: one batched call; the result is a plain tensor
    value = witt.compute(h)
    assert type(value) is torch.Tensor and value.shape == (d,)
    assert fm.last.plan.describe().startswith("stage 0:")


def test_the_class_tree_prints():
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, str(root / "scripts" / "class_tree.py")], cwd=root,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert out.returncode == 0 and "ActivationRef" in out.stdout and "Prompt" in out.stdout
