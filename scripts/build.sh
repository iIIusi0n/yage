#!/usr/bin/env bash
# Build both the server and the kernel library with the local Gaudi SDK.
set -euo pipefail
cd "$(dirname "$0")/.."
"${TPC_CLANG:-tpc-clang}" --version >/dev/null
scripts/gen-bindings.sh
scripts/gen-glue-bindings.sh
cargo build --locked --release --workspace --lib --bin yage
