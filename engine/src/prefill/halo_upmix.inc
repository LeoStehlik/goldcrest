// gfx1151. Eight waves consume the same two 128x64 BF16 panels per
// step. Keep the 16-term WMMA accumulation order and the four separate
// residual scales of gr_upmix_kernel, including the final FP32 sum.
template <bool Prior = false, bool PackB = false>
__global__ void __launch_bounds__(256)
    halo_upmix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu, const float* __restrict__ R,
                      const float* __restrict__ rs, const float* __restrict__ w, float* __restrict__ mixed,
                      uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h, int64_t T,
                      uint16_t* __restrict__ panel = nullptr, const float* prior = nullptr, const float* previous = nullptr) {
    constexpr int M = 128, W = 32, BK = 64, L = 80, NT = 256, A = 2, B = 1;
    const int tid = threadIdx.x, wave = tid >> 5, lo = tid & 15, hi = (tid >> 4) & 1;
    const int m0 = blockIdx.y * M, n0 = blockIdx.x * W;
    const int y0 = wave % (M / (A * 16)) * A * 16, x0 = wave / (M / (A * 16)) * B * 16;
    constexpr int Ap = M * BK / 8 / NT, Bp = W * HC * BK / 8 / NT;
    __shared__ __align__(16) uint16_t sx[M][L], sw[W * HC][L];
    uint4 ax[Ap], aw[Bp];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int p = 0; p < Ap; p++) {
            const int i = tid + p * NT, u = i / (BK / 8), j = i % (BK / 8);
            ax[p] = *reinterpret_cast<const uint4*>(lo16 + min(m0 + u, int(T) - 1) * LR + k0 + j * 8);
        }
#pragma unroll
        for (int p = 0; p < Bp; p++) {
            const int i = tid + p * NT, u = i / (BK / 8), j = i % (BK / 8);
            aw[p] = *reinterpret_cast<const uint4*>(wu + (u / W * N + n0 + u % W) * LR + k0 + j * 8);
        }
    };
    um_f8 acc[A][B][HC] = {};
    fetch(0);
#pragma unroll 1
    for (int k0 = 0; k0 < LR; k0 += BK) {
        if (k0) __syncthreads();
#pragma unroll
        for (int p = 0; p < Ap; p++) {
            const int i = tid + p * NT, u = i / (BK / 8), j = i % (BK / 8);
            *reinterpret_cast<uint4*>(&sx[u][j * 8]) = ax[p];
        }
#pragma unroll
        for (int p = 0; p < Bp; p++) {
            const int i = tid + p * NT, u = i / (BK / 8), j = i % (BK / 8);
            *reinterpret_cast<uint4*>(&sw[u][j * 8]) = aw[p];
        }
        __syncthreads();
        if (k0 + BK < LR) fetch(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
#pragma unroll
            for (int i = 0; i < A; i++) {
                const auto a = um_frag(&sx[y0 + i * 16 + lo][ks]);
#pragma unroll
                for (int j = 0; j < B; j++) {
#pragma unroll
                    for (int ch = 0; ch < HC; ch++) {
                        auto b = um_frag(&sw[ch * W + x0 + j * 16 + lo][ks]);
                        acc[i][j][ch] = um_wmma(a, b, acc[i][j][ch]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < A; i++) {
#pragma unroll
        for (int j = 0; j < B; j++) {
            const int d = n0 + x0 + j * 16 + lo;
#pragma unroll
            for (int p = 0; p < 8; p++) {
                const int t = m0 + y0 + 16 * i + 2 * p + hi;
                if (t >= T) continue;
                float z = 0.0f;
                const float jump = Prior ? __builtin_nontemporal_load(prior + t * N + d) : 0.f;

#pragma unroll
                for (int ch = 0; ch < HC; ch++) {
                    float a = __builtin_nontemporal_load(R + t * D + ch * N + d);
                    if constexpr (Prior) a = fmaf(jump, 2.f * sigm(previous[t * HC + ch] / (float)HC), a);
                    const float x = a * rs[t * HC + ch] * w[ch * N + d];
                    z = fmaf(x, sigm(acc[i][j][ch][p]), z);
                }
                z /= (float)HC;
                if constexpr (PackB) {
                    const int col = (d / 64) * 64;
                    mixed16[col * int(T) + t * 64 + (d & 63)] = bf(z);
                    panel[col * ((int(T) + 127) & -128) + t * 64 + (d & 63)] = hf(z);
                } else {
                    if (mixed) mixed[t * N + d] = z;
                    if (mixed16) mixed16[t * N + d] = bf(z);
                    if (mixed_h) mixed_h[t * N + d] = hf(z);
                    if (panel) panel[(d / 64) * (((int(T) + 127) & -128) * 64) + t * 64 + (d & 63)] = hf(z);
                }
            }
        }
    }
}
