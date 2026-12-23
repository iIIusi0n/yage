#!/bin/bash
# Mirror the working tree to the Gaudi host for building and running there: `~/yage` on it becomes a copy of this
# tree (files that are not here are deleted there; `target/` and the generated bindings are left alone).
# Usage: scripts/sync.sh <ssh host>   (or set YAGE_HOST)
set -euo pipefail
host=${1:-${YAGE_HOST:?usage: scripts/sync.sh <ssh host>}}
root="$(cd "$(dirname "$0")/.." && pwd)"
rsync -a --delete --exclude target/ --exclude .git/ --exclude '__pycache__/' --exclude '.venv/' \
    --exclude /crates/synapse-sys/src/bindings.rs --exclude /crates/yage-kernels/src/glue/ffi.rs \
    "$root/" "$host:yage/"
