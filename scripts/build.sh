#!/usr/bin/env bash
# Build the reviewed source tree once, on the head Spark.
set -euo pipefail
umask 077
out=${1:?usage: build.sh /absolute/state/path}
[[ "$out" = /* ]] || exit 2
root=$(cd "$(dirname "$0")/.." && pwd)
revision=d83e12cc5f76c056a8fb2db1420e984fe11405d3
tree=37737caec6bf7055b84ee98cada385b07f19fe89
zig_hash=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
mkdir -p "$out"
tmp=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export PATH=/usr/local/cuda/bin:$PATH GIT_TERMINAL_PROMPT=0
export ZIG_GLOBAL_CACHE_DIR="$tmp/cache"
cd "$tmp"
git init -q src
git -C src fetch --quiet --depth=1 --no-tags https://github.com/ashhart/TensorFold.git "$revision"
git -C src checkout -q --detach "$revision"
git -C src apply --index "$root/patches/tensorfold.patch"
if [[ "$(git -C src write-tree)" != "$tree" ]]; then
    echo 'Unexpected TensorFold tree after patching' >&2
    exit 1
fi
zig=$(command -v zig || :)
if [[ -z "$zig" || "$("$zig" version)" != 0.17.0 ]]; then
    curl -fsSL --retry 4 --proto '=https' -o zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz
    echo "$zig_hash  zig.tar.xz" | sha256sum --check
    mkdir toolchain
    tar -xJf zig.tar.xz --strip-components=1 -C toolchain
    zig="$tmp/toolchain/zig"
fi
cd src
echo "Building TensorFold $revision (patched tree $tree)"
nice -n 10 "$zig" build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -Dstrip=true -j8 --summary failures
exe="zig-out/native/bin/tensorfold-native"
"$exe" --version
install -m 700 "$exe" "$out/engine.new"
mv -f "$out/engine.new" "$out/engine"
sha256sum "$out/engine"
