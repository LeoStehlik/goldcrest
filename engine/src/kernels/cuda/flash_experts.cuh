// Specializations for the 2560 x 640 UD-Q4_K_XL expert matrices on gfx1151.
// Included by iq_kernels.cu, inside its local namespace.
#pragma once

// Two half-blocks of a Q5_1 weight row contribute to each Q8_1 activation
// block. Load the high bits once and reuse the expanded weights for all
// tokens routed to this expert.
struct FlashQ5Pair {
    float2 dm;
    int a, b, c, d;
};

__device__ __forceinline__ uint32_t flash_hi(uint32_t q) {
    // Each bit in the low nibble becomes bit 4 of a separate byte.
    return ((q & 15u) * 0x02040810u) & 0x10101010u;
}

__device__ __forceinline__ FlashQ5Pair flash_get(const block_q5_1* row, int k) {
    const auto* src = row + (k >> 1);
    const uint32_t hi = uint32_t(get_int_b4(src->qh, 0)) >> ((k & 1) * 8);
    const uint32_t a = get_int_b4(src->qs, (k & 1) * 2), b = get_int_b4(src->qs, (k & 1) * 2 + 1);
    constexpr uint32_t lo = 0x0f0f0f0fu;
    return {__half22float2(src->dm), int((a & lo) | flash_hi(hi)), int((b & lo) | flash_hi(hi >> 4)),
            int(((a >> 4) & lo) | flash_hi(hi >> 16)), int(((b >> 4) & lo) | flash_hi(hi >> 20))};
}

__device__ __forceinline__ float flash_apply(const FlashQ5Pair& w, const block_q8_1* x, int k) {
    const auto* q = x + (k >> 1);
    const int i = (k & 1) * 2;
    const int a = get_int_b4(q->qs, i), b = get_int_b4(q->qs, i + 1);
    const int c = get_int_b4(q->qs, i + 4), d = get_int_b4(q->qs, i + 5);
    constexpr int one = 0x01010101;
    const int m = ggml_cuda_dp4a(w.d, d, ggml_cuda_dp4a(w.c, c, ggml_cuda_dp4a(w.b, b, ggml_cuda_dp4a(w.a, a, 0))));
    const int t = ggml_cuda_dp4a(one, d, ggml_cuda_dp4a(one, c, ggml_cuda_dp4a(one, b, ggml_cuda_dp4a(one, a, 0))));
    const float s = __low2float(q->ds);
    return m * (w.dm.x * s) + t * (w.dm.y * s);
}

__global__ void __launch_bounds__(128) flash_down(
        const unsigned long long* __restrict__ ptr, const int32_t* __restrict__ start,
        const int32_t* __restrict__ groups, const int32_t* __restrict__ dst,
        const block_q8_1* __restrict__ hq, size_t offset, float* __restrict__ out) {
    static_assert(sizeof(block_q5_1) == 24);
    const int lane = threadIdx.x % 8, row = blockIdx.x * 16 + threadIdx.x / 8;
    const int count = *groups;
    for (int g = blockIdx.y; g < count; g += gridDim.y) {
        const int lo = start[g], hi = start[g + 1];
        if (lo >= hi) continue;
        const auto* w = reinterpret_cast<const block_q5_1*>(ptr[g] + offset) + row * 20;
        FlashQ5Pair pairs[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) pairs[j] = flash_get(w, lane + j * 8);
        for (int e = lo; e < hi; ++e) {
            float v[5];
#pragma unroll
            for (int j = 0; j < 5; ++j) v[j] = flash_apply(pairs[j], hq + e * 20, lane + j * 8);
            // Reproduce the original 32-lane reduction over 40 half-blocks.
            // Add k + 32 to lane k before the XOR-16 and XOR-8 stages.
            float acc = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[4]), v[2]), __fadd_rn(v[1], v[3]));
            acc = subwarp_sum<8>(acc);
            if (!lane) out[dst[e] * 2560 + row] = acc;
        }
    }
}

// One wave handles two rows per pass. The ten blocks of a Flash-Next row
// take five iterations. The order of products, the 32-lane sum and the
// hidden activation quantizer are those of native_gu_fused_kernel<12>.
__global__ void __launch_bounds__(256) flash_gate(
        const unsigned long long* __restrict__ ptr, const int* __restrict__ start,
        const int* __restrict__ groups, const int* __restrict__ token,
        const block_q8_1* __restrict__ x, block_q8_1* __restrict__ out, size_t up_bytes) {
    static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q8_1) == 36);
    const int g = blockIdx.y;
    if (g >= *groups) return;
    const int first = start[g], last = start[g + 1];
    if (first >= last) return;
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int pair = (lane / 4) % 4;
    const auto* base = reinterpret_cast<const uint8_t*>(ptr[g]);
    __shared__ float result[4][64];
    for (int i = first; i < last; i += 4) {
        const int count = min(4, last - i);
        if (i > first) __syncthreads();
        auto dot = [&](auto columns) {
            constexpr int C = decltype(columns)::value;
            const block_q8_1* src[C];
#pragma unroll
            for (int j = 0; j < C; ++j) src[j] = x + 80 * token[i + j];
#pragma unroll 1
            for (int row = wave; row < 64; row += 16) {
                float acc[2][C] = {};
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int b = 2 * k + lane / 16;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int idx = row + r * 8;
                        const auto* rows = reinterpret_cast<const block_q4_K*>(base + (idx >= 32 ? up_bytes : 0));
                        const auto& w = rows[(blockIdx.x * 32 + idx % 32) * 10 + b];
                        const int* nib = reinterpret_cast<const int*>(w.qs) + 8 * pair + lane % 4;
                        S27<12>::W z;
                        z.v[0] = __builtin_nontemporal_load(nib);
                        z.v[1] = __builtin_nontemporal_load(nib + 4);
                        k_scale_min(w.scales, 2 * pair, z.aux);
                        z.dm = w.dm;
#pragma unroll
                        for (int j = 0; j < C; ++j)
                            acc[r][j] += S27<12>::apply(z, src[j] + 8 * b, 2 * (lane % 16));
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int j = 0; j < C; ++j) {
                        float a = warp_sum(acc[r][j]);
                        if (lane == 0) result[j][row + r * 8] = a;
                    }
                }
            }
        };
        switch (count) {
            case 1: dot(std::integral_constant<int, 1>{}); break;
            case 2: dot(std::integral_constant<int, 2>{}); break;
            case 3: dot(std::integral_constant<int, 3>{}); break;
            default: dot(std::integral_constant<int, 4>{}); break;
        }
        __syncthreads();
        if (wave < count) {
            const float gg = result[wave][lane], uu = result[wave][32 + lane];
            const float v = (gg / (1.0f + __expf(-gg))) * uu;
            const float amax = warp_max(fabsf(v)), sum = warp_sum(v);
            float scale = q8_1_finite(amax / 127.0f);
            auto& dst = out[(i + wave) * 20 + blockIdx.x];
            dst.qs[lane] = q8_1_quant(v, scale, amax);
            if (!lane) dst.ds = q8_1_ds(scale, sum);
        }
    }
}
