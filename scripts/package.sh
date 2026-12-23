#!/usr/bin/env bash
# Export the committed source needed to build and check a server on a Gaudi host.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ref=$(git rev-parse --verify HEAD)
version=$(git show "$ref:Cargo.toml" | sed -n 's/^version = "\(.*\)"/\1/p')
name="yage-$version"
dest=${1:-target/dist}
mkdir -p "$dest"
files=(.gitignore .github/workflows/ci.yml Cargo.toml Cargo.lock rustfmt.toml LICENSE README.md
       scripts/{build,gen-bindings,gen-glue-bindings,package}.sh scripts/server/{startup,client,compare}.py docs/images/comparison.png)
# Include production source only. Generate SDK bindings on the recipient's machine.
while IFS= read -r -d '' file; do
    case "$file" in
        crates/synapse-sys/src/bindings.rs|crates/yage-kernels/src/glue/ffi.rs) continue ;;
        crates/*/Cargo.toml|crates/*/build.rs|crates/*/src/*.rs|crates/*/tpc/*.[ch]) files+=("$file") ;;
    esac
done < <(git ls-tree -rz --name-only "$ref" crates)
tmp=$(mktemp "$dest/.yage.XXXXXX")
trap 'rm -f "$tmp"' EXIT
git archive --format=tar --prefix="$name/" "$ref" -- "${files[@]}" | gzip -n > "$tmp"
chmod 644 "$tmp"
mv "$tmp" "$dest/$name.tar.gz"
(cd "$dest" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
