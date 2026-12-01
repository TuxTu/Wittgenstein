#!/bin/bash
# One-time setup, per engine (WITT_SERVING=sglang|vllm): build the overlay venv
# inside the engine's image and install witt-engine into it (editable), which
# registers the SGLang plugin entry point.
set -euo pipefail
source "$(dirname "$0")/env.sh"

[ -f "$WITT_SIF" ] || { echo "missing image $WITT_SIF — see README (apptainer pull)"; exit 1; }

apptainer exec --bind /proj "$WITT_SIF" python3 -m venv "$WITT_VENV"
# The image's python3 may itself be a virtualenv (SGLang: /opt/sglang, SGLang
# installed editable from /sgl-workspace). A nested venv would inherit only the
# bare base interpreter, so chain to the image's environment explicitly.
# addsitedir (not a plain path line) also processes the image's own .pth files,
# which is how an editable install is found. The overlay's packages stay first.
PY_SITE=$(apptainer exec --bind /proj "$WITT_SIF" "$WITT_VENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
apptainer exec "$WITT_SIF" python3 -c "import site; print('\\n'.join(site.getsitepackages()))" |
    sed "s|.*|import site; site.addsitedir('&')|" > "$PY_SITE/zz_image.pth"
# The image's Python has no setuptools; the editable build needs it.
apptainer exec --bind /proj "$WITT_SIF" "$WITT_VENV/bin/python" -m pip install --quiet "setuptools>=64"
apptainer exec --bind /proj "$WITT_SIF" "$WITT_VENV/bin/python" -m pip install --quiet \
    --no-deps --no-build-isolation -e "$WITT_ROOT"
# pytest for the test suite, only if the image lacks it
apptainer exec --bind /proj "$WITT_SIF" "$WITT_VENV/bin/python" -c "import pytest" 2>/dev/null \
    || apptainer exec --bind /proj "$WITT_SIF" "$WITT_VENV/bin/python" -m pip install --quiet pytest

if [ "$WITT_SERVING" = sglang ]; then
    apptainer exec --bind /proj "$WITT_SIF" "$WITT_VENV/bin/python" - <<'EOF'
import importlib.metadata as md, sglang
eps = [e for e in md.entry_points(group="sglang.srt.plugins") if e.name == "witt"]
assert eps, "witt plugin entry point not registered"
print(f"sglang {sglang.__version__}; plugin entry point: {eps[0].value}")
EOF
fi
# Every hook target must exist in this engine version (imports only, no GPU).
witt_python "$WITT_ROOT/scripts/check_hooks.py"
