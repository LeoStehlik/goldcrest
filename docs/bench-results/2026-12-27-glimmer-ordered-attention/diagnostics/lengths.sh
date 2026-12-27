#!/usr/bin/env bash
# Build the isolated length sweep. Use a disposable source copy so the normal
# reference tests and worker targets keep their original definitions.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
: "${ROCM_PATH:?point ROCM_PATH at the ROCm root}"
test "$(git -C "$repo" rev-parse HEAD:engine/src/muse_glimmer)" = e8e96cbf8422703a68786b93c82d14158de58892
mkdir "${1:?pass a fresh scratch directory}"
cd "$1"
git -C "$repo" archive HEAD engine | tar -xf -
cp "$here/lengths.cpp" engine/src/muse_glimmer/
cat >> engine/src/muse_glimmer/CMakeLists.txt <<'EOF'

add_executable(muse_length_sweep lengths.cpp)
target_compile_features(muse_length_sweep PRIVATE cxx_std_20)
target_compile_options(muse_length_sweep PRIVATE -fno-fast-math -ffp-contract=off)
target_include_directories(muse_length_sweep PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/stage-reference")
target_link_libraries(muse_length_sweep PRIVATE strata_muse_model)
EOF
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH" HIP_PATH="$ROCM_PATH"
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
    -DSTRATA_MUSE_GLIMMER=ON -DSTRATA_MUSE_LOOP_EXPERIMENT=ON \
    -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_STAGE=ON \
    -DSTRATA_MUSE_GFX1151_WAVE=ON -DSTRATA_MUSE_GFX1151_TAIL=ON \
    -DSTRATA_MUSE_SOURCES="${MUSE_SOURCES:-$PWD/muse-deps}" -DBUILD_TESTING=ON
cmake --build build --target muse_length_sweep -j "${JOBS:-4}"
printf 'Run %s/build/src/muse_glimmer/muse_length_sweep on an idle GPU.\n' "$PWD"
