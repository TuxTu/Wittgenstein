#!/bin/bash
# The CPU suites on every tiny family, on a login node, from a copy of the
# working tree (uncommitted changes included), so editing while it runs is safe.
#   scripts/cpu_families.sh [family ...]        # default: every checkpoint made
set -uo pipefail
cd "$(dirname "$0")/.."
root=$PWD
copy=$(mktemp -d "${TMPDIR:-/tmp}/witt-cpu.XXXXXX")
trap 'rm -rf "$copy"' EXIT
cp -r witt tests examples "$copy/"
source scripts/env.sh
# A thread per core (torch's default) makes tiny models crawl on a shared login node.
export CUDA_VISIBLE_DEVICES= PYTHONSAFEPATH=1 PYTHONPATH="$copy" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
families=("$@")
[ ${#families[@]} -gt 0 ] || families=($(ls models/tiny | grep -v '\.json$'))
for f in "${families[@]}"; do
    out=$(WITT_TEST_MODEL="$root/models/tiny/$f" witt_python -m pytest -q -p no:cacheprovider \
          "$copy/tests" 2>&1 | grep -E "^FAILED|^ERROR|passed|failed|error" | tail -5 | tr '\n' ' ')
    echo "$f: $out"
done
