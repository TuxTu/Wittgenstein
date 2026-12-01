#!/bin/bash
# Print a directory holding the committed code (HEAD), for a GPU job to run:
#   WITT_SRC=$(scripts/snapshot.sh) sbatch -q devel --gpus=1 scripts/test.sbatch
# Jobs wait in the queue for hours; running a snapshot keeps edits made in the
# meantime out of them (env.sh puts WITT_SRC first on PYTHONPATH, ahead of the
# editable install, in every process including SGLang's schedulers).
set -euo pipefail
cd "$(dirname "$0")/.."
dir="$PWD/snapshots/$(git rev-parse --short HEAD)"
if [ ! -d "$dir" ]; then
    mkdir -p "$dir.tmp"
    git archive HEAD | tar -x -C "$dir.tmp"
    mv "$dir.tmp" "$dir"
fi
if [ -n "$(git status --porcelain -- witt tests scripts)" ]; then
    echo "snapshot.sh: uncommitted changes are not in $dir" >&2
fi
echo "$dir"
