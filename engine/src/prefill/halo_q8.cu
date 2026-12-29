// Qwen4 Q8_0, Strix Halo. Use integer WMMA for each exact 32-value dot,
// applying the original scales once and in the original sequence. Keep
// SwiGLU, quantization and the intermediate block layout of i8_expert.cuh.
#include "strata/prefill/halo_q8.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

// Inspired by Gufo v0.45.0's 128-token expert tiles and the FP32 bias
// identity in its W8A8 GEMM. This kernel retains Strata's signed activations,
// block layout, operation order and expert accumulation semantics.
namespace strata::prefill {
namespace {
constexpr int hidden = 2048, width = 512, group_limit = 16, M = 128;
struct Batch {
    const unsigned char* weight[group_limit];
    int first[group_limit + 1], tile[group_limit + 1], count;
};

using Frag = int __attribute__((ext_vector_type(4)));
using Acc = int __attribute__((ext_vector_type(8)));
// Exact integer to FP32 conversion. A block sum can move the mantissa
// by at most 2^19 steps, starting at its midpoint with exponent 23.
__device__ __forceinline__ float unbias(int bits) {
#pragma clang fp reassociate(off) contract(off)
    return __int_as_float(bits) - 0x1.8p23f;
}
struct Block {
    float scale;
    signed char code[32];
};
static_assert(sizeof(Block) == 36);
struct Slice {
    Frag a, b;
    float d;
};
__device__ __forceinline__ Slice load_w(const unsigned char* p) {
    Slice x;
    __half h;
    __builtin_memcpy(&h, p, 2);
    x.d = __half2float(h);
    __builtin_memcpy(&x.a, p + 2, 16);
    __builtin_memcpy(&x.b, p + 18, 16);
    return x;
}
__device__ __forceinline__ Slice load_a(const Block* p) {
    Slice x;
    x.d = p->scale;
    __builtin_memcpy(&x.a, p->code, 16);
    __builtin_memcpy(&x.b, p->code + 16, 16);
    return x;
}
// Adjacent lanes read adjacent K32 blocks of a row. Split their LDS
// destinations into two planes to keep wave fragment reads contiguous.
template <int N> struct Shared {
    Frag a[N], b[N];
    float scale[N];
    __device__ __forceinline__ void put(int i, Slice x) {
        const int j = i / 2 + (i & 1) * (N / 2);
        a[j] = x.a;
        b[j] = x.b;
        scale[j] = x.d;
    }
    __device__ __forceinline__ Slice get(int i) const {
        const int j = i / 2 + (i & 1) * (N / 2);
        return {a[j], b[j], scale[j]};
    }
};

template <bool GU>
__global__ void __launch_bounds__(M * 2) q8_tile(Batch batch, const int* __restrict__ tok, const Block* __restrict__ input,
                                                 Block* __restrict__ mid, float* __restrict__ output) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__)
#error This kernel is only built for gfx1151.
#endif
    // Each wave owns 32 tokens x 64 rows. Gate and up share token loads.
    // 128 rows of Q8_0, staging two 32-code blocks on the 128-token path.
    constexpr int BK = 2;
    constexpr int K = GU ? hidden : width, blocks = K / 32;
    __shared__ Shared<128 * BK> weights;
    __shared__ Shared<M * BK> acts;
    // Grid Y walks a concatenation of per-expert tile ranges.
    // Counters strictly bound the last tile, including partial groups.
    int group = 0;
    while (batch.tile[group + 1] <= int(blockIdx.y)) ++group;
    const int base = batch.first[group] + (int(blockIdx.y) - batch.tile[group]) * M;
    const int live = min(M, batch.first[group + 1] - base);
    const int t = threadIdx.x, wave = t / 32, lo = t & 15, hi = (t >> 4) & 1;
    const int nbase = blockIdx.x * 128;
    const int w = t / BK;
    // Two 64-row stripes, each with 32 gates followed by 32 ups.
    const int feature = GU ? (nbase / 2 + (w & 31) + (w / 64) * 32 + ((w / 32) & 1) * width) : nbase + w;
    const auto* wp = batch.weight[group] + (GU ? 0 : 2 * width * (hidden / 32) * 34) + (feature * blocks + t % BK) * 34;
    const int a = w;
    const bool active = a < live;
    const int token = active ? (GU ? tok[base + a] : base + a) : 0;
    const Block* ap = input + token * blocks + t % BK;
    const int local = (wave / 2) * 32;
    const int col = (wave % 2) * 64;
    float sum[2][4][8] = {};
    Slice wg = load_w(wp), ag{};
    if (active) ag = load_a(ap);
#pragma unroll 1
    for (int k = 0; k < blocks; k += BK) {
        if (k) __syncthreads();
        weights.put(t, wg);
        acts.put(t, ag);
        if (k + BK < blocks) {
            wg = load_w(wp + (k + BK) * 34);
            if (active) ag = load_a(ap + k + BK);
        }
        __syncthreads();
        if (local < live) {
#pragma unroll 1
            for (int step = 0; step < BK; ++step) {
                // Keep one K32 step live. Unrolling both stages exhausted
                // the vector register file on the original prototype.
                Slice wf[4];
#pragma unroll
                for (int f = 0; f < 4; ++f) wf[f] = weights.get((col + 16 * f + lo) * BK + step);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const Slice x = acts.get((local + 16 * r + lo) * BK + step);
                    float dx[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) dx[i] = __shfl(x.d, 2 * i + hi);
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        const Acc start = static_cast<Acc>(0x4b400000);
                        auto v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x.a, true, wf[f].a, start, false);
                        v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x.b, true, wf[f].b, v, false);
#pragma unroll
                        for (int i = 0; i < 8; ++i) sum[r][f][i] = fmaf(unbias(v[i]), dx[i] * wf[f].d, sum[r][f][i]);
                    }
                    // Limit overlap between the two 16-row accumulators.
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    }
    if (local >= live) return;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int pos = local + 16 * r + 2 * i + hi;
            const int dst = base + pos;
            if constexpr (GU) {
                const float g = sum[r][0][i], h = sum[r][1][i];
                const float u = (g / (1.f + __expf(-g))) * sum[r][2][i];
                const float v = (h / (1.f + __expf(-h))) * sum[r][3][i];
                float peak = fmaxf(fabsf(u), fabsf(v));
#pragma unroll
                for (int d = 8; d > 0; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d));
                if (pos < live) {
                    const float inv = 127.f / peak;
                    Block& b = mid[dst * (width / 32) + (nbase + col) / 64];
                    b.code[lo] = peak == 0 ? 0 : (signed char)roundf(u * inv);
                    b.code[lo + 16] = peak == 0 ? 0 : (signed char)roundf(v * inv);
                    if (!lo) b.scale = peak == 0 ? 0.f : 1.f / inv;
                }
            } else if (pos < live) {
#pragma unroll
                for (int f = 0; f < 4; ++f) output[dst * hidden + nbase + col + f * 16 + lo] = sum[r][f][i];
            }
        }
    }
}

void check_launch() {
    if (auto error = hipGetLastError(); error != hipSuccess) {
        std::fprintf(stderr, "halo_q8_prefill: %s\n", hipGetErrorString(error));
        std::exit(1);
    }
}
void launch(Batch& b, const int* token, const Block* input, Block* mid, float* output, hipStream_t stream) {
    b.tile[0] = 0;
    for (int i = 0; i < b.count; ++i) b.tile[i + 1] = b.tile[i] + (b.first[i + 1] - b.first[i] + M - 1) / M;
    q8_tile<true><<<dim3(width / 64, b.tile[b.count]), M * 2, 0, stream>>>(b, token, input, mid, nullptr);
    check_launch();
    q8_tile<false><<<dim3(hidden / 128, b.tile[b.count]), M * 2, 0, stream>>>(b, nullptr, mid, nullptr, output);
    check_launch();
}
} // namespace

bool halo_q8_prefill(const kernels::NativeExpertLayout& l, const uint8_t* const* blobs, const int* offsets, int groups,
                     const int* token, const void* input, void* scratch, float* output, void* stream) {
    if (!blobs || !offsets || !token || !input || !scratch || !output || l.gu_type != 8 || l.d_type != 8 || l.n_embd != hidden ||
        l.n_ff != width || l.gu_row != hidden / 32 * 34 || l.d_row != width / 32 * 34 || l.up_off != l.gu_row * width ||
        l.down_off != l.up_off * 2 || l.bytes != l.down_off + hidden * l.d_row || l.tail_off || l.had_block || l.gu_nib || l.d_signs ||
        groups < 1 || groups > group_limit || offsets[0] != 0 || offsets[groups] <= 0 || offsets[groups] > 1048575)
        return false;
    Batch b{};
    // Size is bounded above so dst * hidden and all tile arithmetic
    // fit in signed 32 bits even for ragged expert buckets.
    b.count = groups;
    for (int i = 0; i < groups; ++i) {
        if (!blobs[i] || offsets[i + 1] < offsets[i]) return false;
        b.weight[i] = blobs[i];
        b.first[i + 1] = offsets[i + 1];
    }
    launch(b, token, static_cast<const Block*>(input), static_cast<Block*>(scratch), output, static_cast<hipStream_t>(stream));

    return true;
}
} // namespace strata::prefill
