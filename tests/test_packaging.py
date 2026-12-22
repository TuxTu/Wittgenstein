"""What the package declares is what it imports."""
import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: Imported by one engine's adapter alone, inside that engine's own environment.
ENGINES = {"sglang", "vllm"}


@pytest.mark.skipif(not (ROOT / "pyproject.toml").exists(), reason="the tests run without the project file")
def test_every_import_is_a_declared_dependency():
    """``pip install`` of this package is enough for the torch engine."""
    text = (ROOT / "pyproject.toml").read_text()
    listed = re.search(r"^dependencies = \[(.*?)\]", text, re.M | re.S).group(1)
    declared = {re.match(r"[A-Za-z0-9_.-]+", d).group().lower() for d in re.findall(r'"([^"]+)"', listed)}
    imported = {}
    for path in (ROOT / "witt").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and not node.level else []
            for name in names:
                imported.setdefault(name.split(".")[0], path.relative_to(ROOT))
    needed = {k: v for k, v in imported.items() if k not in sys.stdlib_module_names | ENGINES | {"witt"}}
    optional = {"einops"}                                    # registered with only when it is there
    missing = {k: str(v) for k, v in needed.items() if k.lower() not in declared | optional}
    assert not missing, f"imported but not in pyproject.toml's dependencies: {missing}"
