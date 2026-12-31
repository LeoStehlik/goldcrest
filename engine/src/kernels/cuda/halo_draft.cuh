// Greedy DFlash-2 proposals on the gfx1151 build. The three-bit estimate
// only chooses draft candidates for an exact Q8_0 re-score. The target's
// vocabulary projection and its scores are independent of this buffer.
#pragma once

namespace strata::kernels::halo_screen {
struct Q80 { half d; int8_t qs[32]; };
struct Q81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q80) == 34 && sizeof(Q81) == 36);

// One row covers 2,048 inputs. Store the low two bits separately from the
// third bit so a wave can unpack four groups of signed bytes per lane.
struct alignas(128) DraftRow {
    uint32_t low[128], high[64];
    half d[64];
};
static_assert(sizeof(DraftRow) == 896);

__device__ __forceinline__ float reduce_gc(float v) {
#define GC_ADD(N) v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), N, 0xf, 0xf, false))
    GC_ADD(0x161); GC_ADD(0x162); GC_ADD(0x164); GC_ADD(0x168);
#undef GC_ADD
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
}

// Fit one scale per Q8_0 block to the signed levels ±1, ±3, ±5 and ±7.
// Start from peak and RMS estimates. Each update solves for the scale
// with the levels held fixed. Only the original weights enter the fit.
__global__ void fit_draft(const Q80* __restrict__ w, DraftRow* __restrict__ out, int n, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = i >> 6, b = i & 63;
    const Q80& a = w[((r * stride) % n) * 64 + b];
    float q[32], ss = 0.f, peak = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        q[j] = float(a.qs[j]);
        ss = fmaf(q[j], q[j], ss);
        peak = fmaxf(peak, fabsf(q[j]));
    }
    float best = 0.f, scale = 1.f;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const float initial = attempt == 0 ? peak / 7 * .99f
            : .29f * sqrtf(ss / 32.f) * (attempt == 1 ? .88f : 1.04f);
        float test = fmaxf(.01f, initial);
        for (int iter = 0; iter < 6; ++iter) {
            float dot = 0.f, energy = 0.f;
            const float inv = .5f / test;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float v = fabsf(q[j]);
                const int g = 2 * min(int(v * inv), 3) + 1;
                dot = fmaf(v, float(g), dot);
                energy += float(g * g);
            }
            const float next = dot / energy;
            const float improvement = test * (dot + dot - test * energy);
            if (improvement > best) {
                scale = test;
                best = improvement;
            }
            if (test == next || next <= 0.f) break;
            test = next;
        }
    }
    uint32_t high = 0;
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        uint32_t low = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = q[z * 16 + j];
            const int k = min(int(fabsf(v) * (.5f / scale)), 3);
            const unsigned val = v < 0.f ? 3 - k : 4 + k;
            low |= (val & 3u) << (8 * (j % 4) + 2 * (j / 4));
            high |= (val >> 2) << (8 * (j % 4) + j / 4 + z * 4);
        }
        out[r].low[2 * b + z] = low;
    }
    out[r].high[b] = high;
    out[r].d[b] = __float2half(__half2float(a.d) * scale);
}

__device__ __forceinline__ int unpack(uint32_t low, uint32_t high, int j, int off) {
    const uint32_t u = ((low >> (j * 2)) & 0x03030303u) | (((high >> (j + off)) & 0x01010101u) << 2);
    // Convert four indices to 2 * u - 7 without carries between bytes.
    return (int) (((u * 2u) + 0x79797979u) ^ 0x80808080u);
}

// A wave screens two rows for all seven draft positions. We initialize a
// padded last pair during fitting but never write an extra output element.
__global__ void __launch_bounds__(128) draft_screen(const DraftRow* __restrict__ w,
                                                    const Q81* __restrict__ x, float* __restrict__ y, int n) {
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    if (r >= n) return;
    float sum[2][7] = {};
#pragma unroll 1
    for (int group = 0; group < 4; ++group) {
        const int block = group * 16 + (lane >> 1);
        uint32_t low[2], high[2];
        float d[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            low[k] = w[r + k].low[32 * group + lane];
            high[k] = w[r + k].high[block];
            d[k] = __half2float(w[r + k].d[block]);
        }
#pragma unroll
        for (int c = 0; c < 7; ++c) {
            const Q81* a = x + 64 * c + block;
            const int* v = reinterpret_cast<const int*>(a->qs + 16 * (lane & 1));
            const float dx = __low2float(a->ds);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int t = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int value = unpack(low[j], high[j], l, (lane & 1) * 4);
                    t = __builtin_amdgcn_sudot4(true, value, true, v[l], t, false);
                }
                sum[j][c] = fmaf(float(t), d[j] * dx, sum[j][c]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int c = 0; c < 7; ++c) {
            const float s = reduce_gc(sum[k][c]);
            if (lane == 0 && r + k < n) y[c * n + r + k] = s;
        }
    }
}

// Select four candidates per permuted group of 256. Restore the original
// vocabulary indices for the existing top-k and pair selector.
__global__ void __launch_bounds__(128) draft_refine(
        const float* __restrict__ approx, const Q80* __restrict__ w, const Q81* __restrict__ x,
        float* __restrict__ y, int n, int stride) {
    const int lane = threadIdx.x & 31;
    const int base = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 256, c = blockIdx.y;
    if (base >= n) return;
    float s[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int id = base + 32 * k + lane;
        s[k] = id < n ? approx[c * n + id] : -INFINITY;
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        float best = -INFINITY;
        int code = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (s[k] > best) { best = s[k]; code = k; }
        }
        float peak = best;
#pragma unroll
        for (int h = 1; h < 32; h *= 2) peak = fmaxf(peak, __shfl_xor(peak, h));
        if (peak == -INFINITY) return;
        const int lead = __ffs((unsigned) __ballot(best == peak)) - 1;
        const int tag = base + lead + 32 * __shfl(code, lead);
        const int r = (tag * stride) % n;
        if (lane == lead) {
#pragma unroll
            for (int k = 0; k < 8; ++k) if (k == code) s[k] = -INFINITY;
        }
        float acc = 0.f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int bi = m * 8 + (lane >> 2), offset = (lane & 3) * 8;
            const auto* xb = x + 64 * c + bi;
            const auto* a = w + 64 * r + bi;
            int2 q;
            __builtin_memcpy(&q, a->qs + offset, 8);
            const int* v = reinterpret_cast<const int*>(xb->qs + offset);
            int dot = __builtin_amdgcn_sudot4(true, q.x, true, v[0], 0, false);
            dot = __builtin_amdgcn_sudot4(true, q.y, true, v[1], dot, false);
            acc = fmaf(__half2float(a->d) * __low2float(xb->ds), float(dot), acc);
        }
        const float val = reduce_gc(acc);
        if (lane == 0) y[c * n + r] = val;
    }
}
}  // namespace strata::kernels::halo_screen

namespace strata::kernels {
void halo_draft_prepare(const void* weights, void* packed, int n, int stride) {
    using namespace halo_screen;
    const int padded = (n + 15) / 16 * 16;
    fit_draft<<<(padded * 64) / 256, 256>>>(
        static_cast<const Q80*>(weights), static_cast<DraftRow*>(packed), n, stride);
}

bool halo_draft_project(const void* weights, const void* packed, const void* x, float* approx,
                        float* out, int n, int stride, void* stream) {
    using namespace halo_screen;
    const auto cs = static_cast<cudaStream_t>(stream);
    draft_screen<<<(n + 7) / 8, 128, 0, cs>>>(
        static_cast<const DraftRow*>(packed), static_cast<const Q81*>(x), approx, n);
    // 0xfefefefe is a finite negative value far below an ordinary logit.
    if (cudaMemsetAsync(out, 0xfe, 7ull * n * sizeof(float), cs) != cudaSuccess) return false;
    draft_refine<<<dim3((n + 1023) / 1024, 7), 128, 0, cs>>>(
        approx, static_cast<const Q80*>(weights), static_cast<const Q81*>(x), out, n, stride);
    return true;
}
}  // namespace strata::kernels
