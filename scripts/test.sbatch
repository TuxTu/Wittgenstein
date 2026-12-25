#!/bin/bash
# Run the test suite on a GPU node, on one serving engine (WITT_SERVING=sglang,
# the default, or vllm), under two engine configurations:
#   default       the engine's defaults: overlap/async scheduling, CUDA graphs
#                 (and torch.compile on vLLM), prefix cache
#   conservative  all of those off
# Submit from the repo root, choosing the GPU on the command line, e.g.
#   sbatch --reservation=1g.10gb -q 1g.10gb --gpus=1 scripts/test.sbatch
#   WITT_SERVING=vllm sbatch -q devel --gpus=1 scripts/test.sbatch
# The model comes from WITT_TEST_MODEL, model-specific engine args from
# WITT_ENGINE_ARGS (JSON); scripts/test_families.sh sets both per family.
# WITT_SRC=$(scripts/snapshot.sh) runs the committed code, not the live tree.
# The jobs are charged to your default Slurm account; SBATCH_ACCOUNT=... names another.
#SBATCH -t 01:00:00
#SBATCH -J witt-test
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh
nvidia-smi -L

case "$WITT_SERVING" in
    sglang) CONSERVATIVE='{"disable_overlap_schedule": true, "disable_cuda_graph": true, "disable_radix_cache": true}' ;;
    vllm)   CONSERVATIVE='{"enforce_eager": true, "enable_prefix_caching": false, "async_scheduling": false}' ;;
esac

status=0
echo "=== default engine configuration ($WITT_SERVING) ==="
witt_python -c "import witt; print('witt from', witt.__file__)"
witt_python -m pytest -q -rs "$WITT_CODE/tests/" "$@" || status=1
echo "=== frontend on the $WITT_SERVING engine ==="
WITT_ENGINE=$WITT_SERVING witt_python -m pytest -q -rs "$WITT_CODE/tests/test_frontend.py" "$@" || status=1
WITT_ENGINE=$WITT_SERVING witt_python -m pytest -q -rs "$WITT_CODE/tests/test_meaning.py" "$@" || status=1
WITT_ENGINE=$WITT_SERVING witt_python -m pytest -q -rs "$WITT_CODE/tests/test_memory_release.py" "$@" || status=1
echo "=== conservative engine configuration ($WITT_SERVING) ==="
# The model's own engine args (WITT_ENGINE_ARGS, if any) plus all of them off.
WITT_ENGINE_ARGS=$(python3 -c 'import json, sys; print(json.dumps({**json.loads(sys.argv[1]), **json.loads(sys.argv[2])}))' \
    "${WITT_ENGINE_ARGS:-{\}}" "$CONSERVATIVE") witt_python -m pytest -q -rs "$WITT_CODE/tests/test_serving.py" "$@" || status=1
exit $status
