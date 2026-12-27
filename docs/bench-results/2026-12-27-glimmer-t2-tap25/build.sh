#!/usr/bin/env bash
# Run from a fresh copy of the experiment files, outside the Strata checkout.
set -euo pipefail
umask 077
: "${ROCM_PATH:?point ROCM_PATH at your ROCm installation}"
repo=$(realpath "${1:?pass a full Skeptikal Strata clone with v2026.12.1}")
rev=3d17bc21294ac3104c7c3025eb6c87f2c7accb95
test "$(git -C "$repo" rev-parse 'v2026.12.1^{commit}')" = "$rev"
mkdir lean
git clone --quiet --no-hardlinks --branch v2026.12.1 --single-branch "$repo" src
test "$(git -C src rev-parse HEAD)" = "$rev"
export HIP_PATH="$ROCM_PATH"
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
build() {
    cmake --build build --target strata-muse-glimmer-loop -j "${JOBS:-6}"
    cp build/strata-muse-glimmer-loop "$1"
    sha256sum "$1"
}
cmake -S src/engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
    -DSTRATA_MUSE_GLIMMER=ON -DSTRATA_MUSE_LOOP_EXPERIMENT=ON \
    -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_STAGE=ON \
    -DSTRATA_MUSE_GFX1151_WAVE=ON -DSTRATA_MUSE_GFX1151_TAIL=ON \
    -DSTRATA_MUSE_SOURCES="${MUSE_SOURCES:-$PWD/build/muse-deps}"
build lean/last
git -C src apply "$PWD/first.patch"
build lean/first
git -C src apply -R "$PWD/first.patch"
cp taplab.hpp src/engine/src/muse_glimmer/
git -C src apply "$PWD/probe.patch"
build probe
