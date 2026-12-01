"""A10 extension (tutorial/10-serving-runtime.md, part 2): measure the kernel paths.

``scripts/bench_kernels.py`` times ``serving.forward.apply_plain`` for an ``add``
OpGroup on both of its paths (``use_slices`` True: one in-place slice per
segment; False: one gather/scatter over all rows), over segment counts S and
segment lengths (rows per segment), on a (2·S·rows, width) tensor with the
segments spaced apart. It first checks that the two paths give the same
tensor (exit status 1 if not). Output, one line per (rows, S):

    rows=<int> segments=<int> slices_us=<float> gather_us=<float> faster=<slices|gather>

then one line per segment length: the smallest S at which gather/scatter was
faster, or none:

    rows=<int> crossover=<int|none>

``--quick`` measures rows in (1, 64) and S in (1, 8, 64); ``--device`` picks
the device (default: cuda when there is one); ``--width`` the row width.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINE = re.compile(r"^rows=(\d+) segments=(\d+) slices_us=([\d.]+) gather_us=([\d.]+) faster=(slices|gather)$")
CROSS = re.compile(r"^rows=(\d+) crossover=(\d+|none)$")


def test_the_benchmark_measures_both_paths():
    script = ROOT / "scripts" / "bench_kernels.py"
    assert script.exists(), "write scripts/bench_kernels.py"
    out = subprocess.run([sys.executable, str(script), "--quick", "--device", "cpu", "--width", "256"],
                         cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    assert out.returncode == 0, out.stdout
    rows = {}
    cross = {}
    for line in out.stdout.splitlines():
        if (m := LINE.match(line.strip())):
            r, s, a, b, faster = int(m[1]), int(m[2]), float(m[3]), float(m[4]), m[5]
            assert a > 0 and b > 0
            assert faster == ("slices" if a <= b else "gather"), line
            rows[(r, s)] = faster
        elif (m := CROSS.match(line.strip())):
            cross[int(m[1])] = m[2]
    assert set(rows) == {(r, s) for r in (1, 64) for s in (1, 8, 64)}, out.stdout
    for r in (1, 64):
        gather_at = [s for s in (1, 8, 64) if rows[(r, s)] == "gather"]
        assert cross[r] == (str(gather_at[0]) if gather_at else "none"), out.stdout
