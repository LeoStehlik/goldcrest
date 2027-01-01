// Qwen4 Q8_0, Strix Halo. Use integer WMMA for each exact 32-value dot,
// applying the original scales once and in the original sequence. Keep
// SwiGLU, quantization and the intermediate block layout of i8_expert.cuh.
#include "strata/prefill/halo_q8.hpp"
#include <algorithm>
#include <type_traits>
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

// A resident layer has at most 65,536 routed rows at the largest
// supported prompt chunk. Each expert adds at most one partial tile.
// Each word names an expert, its first row and the number of active rows.
struct Layer {
    const unsigned char* weight[256];
    uint32_t plan[768];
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

template<bool GU,bool Separated>
__device__ __forceinline__ Slice read_unit(const unsigned char* base,int block) {
    if constexpr(!Separated) return load_w(base+block*34);
    constexpr int n=GU?256:64;
    const auto* panel=base+(block/n)*n*34;
    const int k=block%n;
    Slice r;
    r.d=__half2float(reinterpret_cast<const __half*>(panel+32*n)[k]);
    r.a=reinterpret_cast<const Frag*>(panel+32*k)[0];
    r.b=reinterpret_cast<const Frag*>(panel+32*k)[1];
    return r;
}
template <bool GU, bool Separated=false,class Plan>
__global__ void __launch_bounds__(M * 2) q8_tile(Plan batch, const int* __restrict__ tok, const Block* __restrict__ input,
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
    int group = 0, base, live;
    if constexpr (std::is_same_v<Plan, Layer>) {
        const uint32_t tile = batch.plan[blockIdx.y];
        group = int(tile >> 24);
        base = int(tile & 0xffffu);
        live = 1 + int((tile >> 16) & 127u);
    } else {
        while (batch.tile[group + 1] <= int(blockIdx.y))
            ++group;
        base = batch.first[group] + (int(blockIdx.y) - batch.tile[group]) * M;
        live = min(M, batch.first[group + 1] - base);
    }
    const int t = threadIdx.x, wave = t / 32, lo = t & 15, hi = (t >> 4) & 1;
    const int nbase = blockIdx.x * 128;
    const int w = t / BK;
    // Two 64-row stripes, each with 32 gates followed by 32 ups.
    const int feature = GU ? (nbase / 2 + (w & 31) + (w / 64) * 32 + ((w / 32) & 1) * width) : nbase + w;
    const auto* wp = batch.weight[group] + (GU ? 0 : 2 * width * (hidden / 32) * 34);
    const int wb = feature * blocks + t % BK;
    const int a = w;
    const bool active = a < live;
    const int token = active ? (GU ? tok[base + a] : base + a) : 0;
    const Block* ap = input + token * blocks + t % BK;
    const int local = (wave / 2) * 32;
    const int col = (wave % 2) * 64;
    float sum[2][4][8] = {};
    Slice wg = read_unit<GU,Separated>(wp,wb), ag{};
    if (active) ag = load_a(ap);
#pragma unroll 1
    for (int k = 0; k < blocks; k += BK) {
        if (k) __syncthreads();
        weights.put(t, wg);
        acts.put(t, ag);
        if (k + BK < blocks) {
            wg = read_unit<GU,Separated>(wp,wb+k+BK);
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
// Up to 262144 routed rows and 256 experts produce at most 2048+255
// tiles. Per tile, store the expert (8 bits), live rows minus one (7)
// and cumulative padding before this tile (17). Subtracting the padding
// from the nominal tile offset recovers the first live input row.
struct Wide {
    const unsigned char* weight[256];
    uint32_t plan[2304];
    int pitch, rows;
};
namespace wide_q8 {
using Pair = _Float16 __attribute__((ext_vector_type(2)));
using Frag16 = _Float16 __attribute__((ext_vector_type(16)));
using Acc8 = float __attribute__((ext_vector_type(8)));
using Pack = uint32_t __attribute__((ext_vector_type(4)));
struct W {
    uint32_t words[8];
    _Float16 scale;
};
__device__ __forceinline__ W getw(const unsigned char* p) {
    W w;
    __builtin_memcpy(&w.scale, p, 2);
    __builtin_memcpy(w.words, p + 2, 32);
    return w;
}
__device__ __forceinline__ Pack expand2(uint32_t x, uint32_t y, _Float16 d) {
    const Pair bias{(_Float16)-1152, (_Float16)-1152};
    const Pair scale{d, d};
    auto p = x ^ 0x80808080u, q = y ^ 0x80808080u;
    Pair v[4];
    v[0] = (__builtin_bit_cast(Pair, __builtin_amdgcn_perm(0x64646464u, p, 0x07010700u)) + bias) * scale;
    v[1] = (__builtin_bit_cast(Pair, __builtin_amdgcn_perm(0x64646464u, p, 0x07030702u)) + bias) * scale;
    v[2] = (__builtin_bit_cast(Pair, __builtin_amdgcn_perm(0x64646464u, q, 0x07010700u)) + bias) * scale;
    v[3] = (__builtin_bit_cast(Pair, __builtin_amdgcn_perm(0x64646464u, q, 0x07030702u)) + bias) * scale;
    return __builtin_bit_cast(Pack, v);
}
__device__ __forceinline__ Frag16 frag(const _Float16* x) {
    Pack v[2];
    __builtin_memcpy(v, x, 32);
    return __builtin_bit_cast(Frag16, v);
}
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template<bool GU,bool Separated>
__device__ __forceinline__ W load_block(const unsigned char* base,int block) {
    if constexpr(!Separated) return getw(base+block*34);
    constexpr int n=GU?256:64;
    const auto* panel=base+(block/n)*n*34;
    const int i=block%n;
    W r;
    r.scale=reinterpret_cast<const _Float16*>(panel+32*n)[i];
    __builtin_memcpy(r.words,panel+32*i,32);
    return r;
}
template <bool GU, int BM, int BN, int BK, int WM, int WN, int PAD,bool Separated=false, class Plan>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
    expand_q8(Plan batch, const int* __restrict__ tok, const _Float16* __restrict__ input, _Float16* __restrict__ mid,
              _Float16* __restrict__ out) {
    constexpr int H = 2048, F = 512, K = GU ? H : F;
    constexpr int NT = (BM / WM) * (BN / WN) * 32, LD = BK + PAD, AX = (BM * BK) / (NT * 8), WX = (BN * BK) / (NT * 32),
                  R = WM / 16, C = WN / 16;
    static_assert(BM * BK == NT * AX * 8 && BN * BK == NT * WX * 32 && C % 2 == 0);
    const uint32_t tile = batch.plan[blockIdx.y];
    const int group = int(tile >> 24), base = int(blockIdx.y) * 128 - int(tile & 0x1ffffu), live = 1 + int((tile >> 17) & 127u);
    const int t = threadIdx.x, wave = t / 32, lo = t & 15, hi = t / 16 & 1;
    const int local = (wave % (BM / WM)) * WM, n = (wave / (BM / WM)) * WN;
    const int nb = int(blockIdx.x) * BN;
    __shared__ __align__(16) _Float16 act[BM][LD], weight[BN][LD];
    const auto* wp=batch.weight[group] + (GU ? 0 : 2 * H * F / 32 * 34);
    int wi[WX];
    const _Float16* ap[AX];
#pragma unroll
    for (int j = 0; j < AX; j++) {
        const int row = (t + NT * j) / (BK / 8), z = t % (BK / 8);
        const int id = base + min(row, live - 1);
        ap[j] = input + (GU ? tok[id] : id) * (GU ? 64 : K) + 8 * z;
    }
#pragma unroll
    for (int j = 0; j < WX; j++) {
        const int row = (t + NT * j) / (BK / 32);
        const int feat = GU ? nb / 2 + (row / WN) * (WN / 2) + (row % (WN / 2)) + ((row / (WN / 2)) & 1) * F : nb + row;
        wi[j] = feat * (K / 32) + t % (BK / 32);
    }
    Pack a[AX];
    W w[WX];
    auto fetch = [&](int k) {
#pragma unroll
        for (int i = 0; i < AX; i++)
            a[i] = *reinterpret_cast<const Pack*>(ap[i] + k * (GU ? batch.pitch : 1));
#pragma unroll
        for (int i = 0; i < WX; i++)
            w[i] = load_block<GU,Separated>(wp,wi[i]+k/32);
    };
    auto put = [&] {
#pragma unroll
        for (int i = 0; i < AX; i++) {
            const int row = (t + i * NT) / (BK / 8), d = t % (BK / 8) * 8;
            *reinterpret_cast<Pack*>(&act[row][d]) = a[i];
        }
#pragma unroll
        for (int i = 0; i < WX; i++) {
            const int row = (t + i * NT) / (BK / 32), d = t % (BK / 32) * 32;
#pragma unroll
            for (int j = 0; j < 4; j++)
                *reinterpret_cast<Pack*>(&weight[row][d + 8 * j]) =
                    expand2(w[i].words[2 * j], w[i].words[2 * j + 1], w[i].scale);
        }
    };
    Acc8 c[R][C] = {};
    fetch(0);
#pragma unroll 1
    for (int k = 0; k < K; k += BK) {
        if (k) barrier();
        put();
        barrier();
        if (k + BK < K) fetch(k + BK);
        if (local >= live) continue;
#pragma unroll
        for (int j = 0; j < BK; j += 16) {
            Frag16 av[R], ww[C];
#pragma unroll
            for (int f = 0; f < C; f++)
                ww[f] = frag(&weight[n + f * 16 + lo][j]);
#pragma unroll
            for (int i = 0; i < R; i++)
                av[i] = frag(&act[local + i * 16 + lo][j]);
#pragma unroll
            for (int i = 0; i < R; i++) {
#pragma unroll
                for (int f = 0; f < C; f++)
                    c[i][f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av[i], ww[f], c[i][f]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int y = local + r * 16 + 2 * i + hi;
            if (y >= live) continue;
            int dest = base + y;
#pragma unroll
            for (int f = 0; f < (GU ? C / 2 : C); f++) {
                if constexpr (GU) {
                    float gate = c[r][f][i];
                    const int col = (nb + n) / 2 + f * 16 + lo;
                    mid[dest * F + col] = (_Float16)((gate / (1.f + __expf(-gate))) * c[r][f + C / 2][i]);
                } else
                    out[dest * H + nb + n + f * 16 + lo] = c[r][f][i];
            }
        }
    }
}
} // namespace wide_q8

} // namespace

bool halo_q8_wide_layer(const kernels::NativeExpertLayout& l, const uint8_t* const* blobs, const int* offsets, int groups,
                        const int* token, const void* panels, void* scratch, void* output, void* stream, int rows, bool separated) {
    if (!blobs || !offsets || !token || !panels || !scratch || !output || l.gu_type != 8 || l.d_type != 8 ||
        l.n_embd != hidden || l.n_ff != width || l.gu_row != hidden / 32 * 34 || l.d_row != width / 32 * 34 ||
        l.up_off != l.gu_row * width || l.down_off != l.up_off * 2 || l.bytes != l.down_off + hidden * l.d_row || l.tail_off ||
        l.had_block || l.gu_nib || l.d_signs || groups < 1 || groups > 256 || offsets[0] != 0 || offsets[groups] <= 0 ||
        offsets[groups] > 262144)
        return false;
    if (rows < 4089 || rows > 32768 || offsets[groups] > rows * 8) return false;
    Wide layer{};
    int count = 0;
    for (int i = 0; i < groups; ++i) {
        if (!blobs[i] || offsets[i + 1] < offsets[i] || offsets[i + 1] > offsets[groups]) return false;
        layer.weight[i] = blobs[i];
        for (int row = offsets[i]; row < offsets[i + 1]; row += M) {
            const int live = std::min(M, offsets[i + 1] - row);
            if (count >= 2304) return false;
            layer.plan[count] = (uint32_t(i) << 24) | (uint32_t(live - 1) << 17) | uint32_t(count * 128 - row);
            ++count;
        }
    }
    auto s = static_cast<hipStream_t>(stream);

    auto* mid = static_cast<_Float16*>(scratch);

    layer.rows = offsets[groups];
    layer.pitch = (rows + 127) & -128;
    // [K/64, rounded tokens, 64] FP16 input. Never requantise routed
    // activations to Q8. The down product stores FP16 after FP32 accumulation.
    const auto* q = static_cast<const _Float16*>(panels);
    if(separated) {
        wide_q8::expand_q8<true, 128, 128, 64, 64, 64, 8,true><<<dim3(8, count), 128, 0, s>>>(layer, token, q, mid, nullptr);
        check_launch();
        wide_q8::expand_q8<false, 128, 128, 64, 64, 64, 8,true>
            <<<dim3(16, count), 128, 0, s>>>(layer, nullptr, mid, nullptr, static_cast<_Float16*>(output));
        check_launch();
    } else {
        wide_q8::expand_q8<true, 128, 128, 64, 64, 64, 8><<<dim3(8, count), 128, 0, s>>>(layer, token, q, mid, nullptr);
        check_launch();
        wide_q8::expand_q8<false, 128, 128, 64, 64, 64, 8>
            <<<dim3(16, count), 128, 0, s>>>(layer, nullptr, mid, nullptr, static_cast<_Float16*>(output));
        check_launch();
    }
    return true;
}
bool halo_q8_layer(const kernels::NativeExpertLayout& l, const uint8_t* const* blobs, const int* offsets, int groups,
                   const int* token, const void* input, void* scratch, float* output, void* stream, bool separated) {
    if (!blobs || !offsets || !token || !input || !scratch || !output || l.gu_type != 8 || l.d_type != 8 ||
        l.n_embd != hidden || l.n_ff != width || l.gu_row != hidden / 32 * 34 || l.d_row != width / 32 * 34 ||
        l.up_off != l.gu_row * width || l.down_off != l.up_off * 2 || l.bytes != l.down_off + hidden * l.d_row || l.tail_off ||
        l.had_block || l.gu_nib || l.d_signs || groups < 1 || groups > 256 || offsets[0] != 0 || offsets[groups] <= 0 ||
        offsets[groups] > 65536)
        return false;
    Layer layer{};
    int count = 0;
    for (int i = 0; i < groups; ++i) {
        if (!blobs[i] || offsets[i + 1] < offsets[i] || offsets[i + 1] > offsets[groups]) return false;
        layer.weight[i] = blobs[i];
        for (int row = offsets[i]; row < offsets[i + 1]; row += M) {
            const int live = std::min(M, offsets[i + 1] - row);
            if (count >= 768) return false;
            layer.plan[count++] = (uint32_t(i) << 24) | (uint32_t(live - 1) << 16) | uint32_t(row);
        }
    }
    auto s = static_cast<hipStream_t>(stream);
    auto* mid = static_cast<Block*>(scratch);
    if(separated) {
        q8_tile<true,true><<<dim3(width / 64, count), M * 2, 0, s>>>(layer, token, static_cast<const Block*>(input), mid, nullptr);
        check_launch();
        q8_tile<false,true><<<dim3(hidden / 128, count), M * 2, 0, s>>>(layer, nullptr, mid, nullptr, output);
        check_launch();
    } else {
        q8_tile<true><<<dim3(width / 64, count), M * 2, 0, s>>>(layer, token, static_cast<const Block*>(input), mid, nullptr);
        check_launch();
        q8_tile<false><<<dim3(hidden / 128, count), M * 2, 0, s>>>(layer, nullptr, mid, nullptr, output);
        check_launch();
    }
    return true;
}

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
