#!/usr/bin/env bash
# Build the standalone Qwen4 readers from the same source as the v2027.1.1 release.
set -euo pipefail
umask 077
if [[ $# != 1 ]]; then
    echo "Usage: ROCM_PATH=/path/to/sdk $0 NEW_OUTPUT_DIR" >&2
    exit 2
fi
: "${ROCM_PATH:?set ROCM_PATH to the ROCm SDK root}"
sdk=$(realpath -e "$ROCM_PATH")
root=$(cd "$(dirname "$0")/../.." && pwd)
source_rev=f7467d23dccb86c3ca4f062203f5d1bf63351626
asset=goldcrest-v2027.1.1-gfx1151-qwen4-vision.tar.gz
mkdir "$1"
out=$(cd "$1" && pwd)
cd "$root"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
pkg="$work/vision"
mkdir -p "$pkg/bin" "$work/src"
git archive "$source_rev" LICENSE engine/cmake/strata_symbols.cmake engine/third_party/stb \
    engine/include/strata/core/kpack_path.hpp terminal/tools/vision | tar -xf - -C "$work/src"

build() {
    local dir="$work/$1"
    shift
    cmake -S "$work/src/terminal/tools/vision" -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_PORTABLE=ON "$@"
    cmake --build "$dir" --target strata-vision --parallel "${JOBS:-4}"
}
build cpu
cmake --build "$work/cpu" --target strata-vision-arch-test
"$work/cpu/bin/strata-vision-arch-test"
# Keep clang's per-file ID independent of the temporary source directory.
launcher="python3;-ISB;$root/tools/tiercel/hip_cuid.py;$work"
build hip -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx1151 \
    -DCMAKE_PREFIX_PATH="$sdk" -DCMAKE_HIP_COMPILER="$sdk/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$sdk" -DCMAKE_HIP_FLAGS="--rocm-path=$sdk -ffile-prefix-map=$work/=./" \
    -DCMAKE_HIP_COMPILER_LAUNCHER="$launcher"
install -m 0755 "$work/cpu/bin/strata-vision" "$work/hip/bin/strata-vision-hip" "$pkg/bin/"
"$pkg/bin/strata-vision" --version | grep -Fx 'strata-vision'
LD_LIBRARY_PATH="$sdk/lib:$sdk/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$pkg/bin/strata-vision-hip" --version | grep -Fx 'strata-vision hip (GPU architectures: gfx1151)'
install -m 0755 tools/tiercel/vision/{start,check}.py "$pkg/"
install -m 0644 "$work/src/LICENSE" "$pkg/"
install -m 0644 "$work/src/engine/third_party/stb/LICENSE" "$pkg/LICENSE-stb"
install -m 0644 docs/QWEN4_VISION.md "$pkg/README.md"
(
    cd "$pkg"
    chmod 0755 . bin
    sha256sum LICENSE LICENSE-stb README.md bin/strata-vision bin/strata-vision-hip check.py start.py > SHA256SUMS
    chmod 0644 SHA256SUMS
    sha256sum --strict -c SHA256SUMS
)
tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner --mtime=@0 -C "$work" -cf - vision \
    | gzip -n -6 > "$out/$asset"
(cd "$out" && sha256sum "$asset" > "$asset.sha256" && sha256sum --strict -c "$asset.sha256")
