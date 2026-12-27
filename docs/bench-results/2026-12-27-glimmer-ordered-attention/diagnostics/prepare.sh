#!/usr/bin/env bash
# Build the two local diagnostics in a new private directory. No GPU work or service changes.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
tap="$here/../../2026-12-27-glimmer-t2-tap25"
old=3d17bc21294ac3104c7c3025eb6c87f2c7accb95
test "$(git -C "$repo" rev-parse 'v2026.12.1^{commit}')" = "$old"
git -C "$repo" cat-file -e da0bdd2502ae83270b1314d207655244cebfbfae^{commit}
: "${MODELS:?point MODELS at the model directory}"
: "${ADAPTER:?set the absolute path to the v2026.12.1 adapter file}"
: "${ROCM_PATH:?set the ROCm root}"
[[ $MODELS = /* && $ADAPTER = /* && $ROCM_PATH = /* ]]
test -d "$MODELS/INT4"
test -f "$ADAPTER"
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH" HIP_PATH="$ROCM_PATH"
mkdir "${1:?pass a fresh scratch directory outside this repo}"
cd "$1"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Use a scratch directory outside any checkout." >&2
    exit 1
fi
cp "$tap"/{bench.py,measure.py,state.py,tasks.json,ref.json,make_long.py} .
cp "$here"/{verify.py,workload.py} .
cp "$here"/../fixtures.json .
patch --fuzz=0 -p1 < "$here/serve.patch"
python3 -B make_long.py "$repo"
for kind in release trial; do
    mkdir "$kind" "$kind-src"
    rev=HEAD
    if [[ $kind == release ]]; then rev=$old; fi
    git -C "$repo" archive "$rev" engine | tar -xf - -C "$kind-src"
    git -C "$kind-src" apply "$tap/probe.patch"
    git -C "$kind-src" apply "$here/rows.patch"
    cp "$tap/taplab.hpp" "$kind-src/engine/src/muse_glimmer/"
    if [[ ${PREPARE_ONLY:-0} == 1 ]]; then continue; fi
    cmake -S "$kind-src/engine" -B "$kind-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
        -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
        -DSTRATA_MUSE_GLIMMER=ON -DSTRATA_MUSE_LOOP_EXPERIMENT=ON \
        -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_STAGE=ON \
        -DSTRATA_MUSE_GFX1151_WAVE=ON -DSTRATA_MUSE_GFX1151_TAIL=ON \
        -DSTRATA_MUSE_SOURCES="${MUSE_SOURCES:-$PWD/muse-deps}"
    cmake --build "$kind-build" --target strata-muse-glimmer-loop -j "${JOBS:-4}"
    cp "$kind-build/strata-muse-glimmer-loop" "$kind/probe"
    sha256sum "$kind/probe"
done
