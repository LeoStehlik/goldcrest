#!/usr/bin/env bash
# Build the engine pinned in the selected Goldcrest or Skeptikal Techie package.
set -euo pipefail
if [[ $# -lt 2 || ( $1 != qwen4-q8-bf16 && $1 != qwen4-order && $1 != qwen4-prefill && $1 != qwen4-decode && $1 != qwen4-wide && $1 != flash-next-t2 && $1 != flash-next-decode ) ]]; then
    echo "Usage: $0 qwen4-q8-bf16|qwen4-order|qwen4-prefill|qwen4-wide|qwen4-decode|flash-next-t2|flash-next-decode NEW_BUILD_DIR [additional CMake options ...]" >&2
    exit 2
fi
: "${ROCM_PATH:?set ROCM_PATH to the ROCm SDK root}"
root=$(cd "$(dirname "$0")/../.." && pwd)
name=$1
rev=$(python3 -ISB - "$root" "$name" <<'PYMETA'
from pathlib import Path
import sys
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "tools/tiercel"))
import maintenance_check as pins
print({
    "flash-next-t2": pins.FLASH_SOURCE,
    "flash-next-decode": pins.FLASH_DECODE_SOURCE,
    "qwen4-q8-bf16": pins.Q_SOURCE,
    "qwen4-order": pins.ORDER_SOURCE,
    "qwen4-prefill": pins.FAST_SOURCE,
    "qwen4-wide": pins.WIDE_SOURCE,
    "qwen4-decode": pins.SUSTAIN_SOURCE,
}[sys.argv[2]])
PYMETA
)
git -C "$root" cat-file -e "$rev^{commit}" || { echo "Fetch the tag with full history first." >&2; exit 1; }
mkdir -p "$(dirname "$2")"
mkdir "$2" || { echo "Choose a new build directory." >&2; exit 1; }
build=$(cd "$2" && pwd)
shift 2
tree="$build/src"
# clang's CUID includes the relative tree name and every prefix-map argument.
# Match the measured Qwen4 build layout while keeping absolute roots portable.
if [[ $name == qwen4-prefill || $name == qwen4-wide || $name == qwen4-decode ]]; then
    tree="$build/strata"
elif [[ $name == flash-next-decode ]]; then
    tree="$build/tree"
fi
mkdir "$tree"
git -C "$root" archive "$rev" | tar -xf - -C "$tree"
printf '%s\n' "$rev" > "$build/engine-source.txt"
# q36_engine.cu uses __FILE__ in HIP errors. Keep the build host's absolute
# checkout path out of those strings, including in otherwise identical rebuilds.
hip_flags="--rocm-path=$ROCM_PATH -ffile-prefix-map=$tree/=./"
if [[ $name == qwen4-prefill || $name == qwen4-wide || $name == qwen4-decode ]]; then
    hip_flags+=" -ffile-prefix-map=$build/build/src/=./"
fi
launcher="python3;-ISB;$root/tools/tiercel/hip_cuid.py;$build"
if [[ $name == flash-next-t2 || $name == flash-next-decode ]]; then
    extra=()
    if [[ $name == flash-next-decode ]]; then
        extra+=(-DGOLDCREST_FLASH_T2=ON)
    fi
    exec bash "$tree/tools/tiercel/build-hip.sh" loop "$build/out" -DCMAKE_HIP_FLAGS="$hip_flags" \
        -DCMAKE_HIP_COMPILER_LAUNCHER="$launcher" "$@" "${extra[@]}"
fi
out="$build/out"
if [[ $name == qwen4-prefill || $name == qwen4-wide || $name == qwen4-decode ]]; then
    # CMake includes the generated geometry directory in each HIP command.
    out="$build/build/out"
    ln -s build/out "$build/out"
fi
cmake -S "$tree/engine" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_HALO_Q4_BUILD=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_FLASH_NEXT_HIP_LOOP=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_FLAGS="$hip_flags" -DCMAKE_HIP_COMPILER_LAUNCHER="$launcher" "$@"
for flag in STRATA_SESSION_SHA256 STRATA_SESSION_URING; do
    grep -q -- "-D$flag" "$out/build.ninja" || { echo "Missing $flag. Check liburing and OpenSSL development files." >&2; exit 1; }
done
extra=()
if [[ $name == qwen4-prefill || $name == qwen4-wide || $name == qwen4-decode ]]; then
    extra=(hip_halo_q8_parity hip_halo_gates_parity)
fi
cmake --build "$out" -j "${JOBS:-3}" --target strata hip_halo_inject_parity hip_halo_down_parity hip_select_long_parity hip_attn_v3_parity "${extra[@]}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$ROCM_PATH/lib}"
"$out/strata" --version
test "$("$out/strata" --geometry)" = q4_lite
ctest --test-dir "$out" --output-on-failure --timeout 120 --no-tests=error \
  -R '^hip_(halo_(down|inject|gates|q8)_(parity|verify)|attn_v3_parity_[01]|select_long_parity(_n3)?)$'
