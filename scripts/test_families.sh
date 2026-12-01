#!/bin/bash
# Run the test suite once per architecture family: one job per tiny checkpoint
# from scripts/make_tiny.py, each under both engine configurations (test.sbatch).
#
#   scripts/test_families.sh [family ...]       # default: every checkpoint made
#   SBATCH_ARGS="-q devel --gpus=1" scripts/test_families.sh qwen3_moe
#   WITT_SERVING=vllm scripts/test_families.sh     # the same suites on vLLM
#
# The jobs run a snapshot of the committed code (scripts/snapshot.sh).
#
# Logs: logs/witt-test-<family>-<job id>.out
set -euo pipefail
cd "$(dirname "$0")/.."
SBATCH_ARGS=${SBATCH_ARGS:---reservation=1g.10gb -q 1g.10gb --gpus=1}
WITT_SRC=${WITT_SRC:-$(scripts/snapshot.sh)}
export WITT_SRC
families=("$@")
[ ${#families[@]} -gt 0 ] || families=($(ls models/tiny | grep -v '\.json$'))
# Engine args a family needs on this hardware, unrelated to witt: SGLang forces a
# non-FlashInfer backend for OLMo 2 and its FA3 choice fails to capture on A100.
declare -A ENGINE=()
[ "${WITT_SERVING:-sglang}" = sglang ] && ENGINE[olmo2]='{"attention_backend": "triton"}'
for f in "${families[@]}"; do
    [ -d "models/tiny/$f" ] || { echo "no checkpoint models/tiny/$f (run scripts/make_tiny.py)"; exit 1; }
    # shellcheck disable=SC2086
    WITT_TEST_MODEL="models/tiny/$f" WITT_ENGINE_ARGS="${ENGINE[$f]:-{\}}" sbatch --parsable $SBATCH_ARGS -J "witt-test-$f" scripts/test.sbatch \
        | sed "s/^/$f: job /"
done
