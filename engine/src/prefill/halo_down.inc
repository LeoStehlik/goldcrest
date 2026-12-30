namespace wide_bf16 {
using F8 = float __attribute__((ext_vector_type(8)));
using H16 = __bf16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ H16 fragment(const uint16_t* p) {
    uint4 x[2];
    __builtin_memcpy(x, p, 32);
    return __builtin_bit_cast(H16, x);
}

template <int MT, int NT, int MW, int NW, int BK, int STEP, int S = 0>
__global__ void __launch_bounds__((MT / MW) * (NT / NW) * 32)
    kpanel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int rows, int K, int N,
           int ldx, const uint16_t* __restrict__ sec = nullptr) {
    constexpr int L = BK + 8, Threads = (MT / MW) * (NT / NW) * 32, LA = MT * BK / Threads / 8, LB = NT * BK / Threads / 8;
    static_assert(LA * Threads * 8 == MT * BK && LB * Threads * 8 == NT * BK);
    constexpr int A = MW / 16, B = NW / 16;
    int m0 = blockIdx.x * MT, n0 = blockIdx.y * NT;
    int t = threadIdx.x, wi = t / 32, lo = t & 15, hi = t / 16 & 1;
    int mm = wi % (MT / MW) * MW, nn = wi / (MT / MW) * NW;
    __shared__ __align__(16) uint16_t a[MT][L], b[NT][L];
    uint4 ax[LA], wx[LB];
    auto fetch = [&](int k) {
#pragma unroll
        for (int i = 0; i < LA; i++) {
            int u = (t + i * Threads) / (BK / 8), v = t % (BK / 8) * 8;
            ax[i] = *reinterpret_cast<const uint4*>(
                x + ((S & 2) ? k * rows + min(m0 + u, rows - 1) * 64 + v : min(m0 + u, rows - 1) * ldx + k + v));
        }
#pragma unroll
        for (int i = 0; i < LB; i++) {
            int u = (t + i * Threads) / (BK / 8), v = t % (BK / 8) * 8;
            if constexpr (S & 8) {
                const uint16_t* src = u >= 32 ? sec : w;
                wx[i] = *reinterpret_cast<const uint4*>(src + (u & 31) * K + k + v);
            } else
                wx[i] = *reinterpret_cast<const uint4*>(w + (n0 + u) * K + k + v);
        }
    };
    auto put = [&] {
#pragma unroll
        for (int i = 0; i < LA; i++)
            *reinterpret_cast<uint4*>(&a[(t + i * Threads) / (BK / 8)][t % (BK / 8) * 8]) = ax[i];
#pragma unroll
        for (int i = 0; i < LB; i++)
            *reinterpret_cast<uint4*>(&b[(t + i * Threads) / (BK / 8)][t % (BK / 8) * 8]) = wx[i];
    };
    F8 acc[A][B] = {}, sum[A][B] = {};
    fetch(0);
#pragma unroll 1
    for (int k = 0; k < K; k += BK) {
        if (k) __syncthreads();
        put();
        if (!(S & 1) && k + BK < K) fetch(k + BK);
        __syncthreads();
        if ((S & 1) && k + BK < K) fetch(k + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            H16 av[A], bv[B];
#pragma unroll
            for (int i = 0; i < A; i++)
                av[i] = fragment(&a[mm + 16 * i + lo][ks]);
#pragma unroll
            for (int j = 0; j < B; j++)
                bv[j] = fragment(&b[nn + 16 * j + lo][ks]);
#pragma unroll
            for (int i = 0; i < A; i++) {
#pragma unroll
                for (int j = 0; j < B; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av[i], bv[j], acc[i][j]);
            }
        }
        if constexpr (STEP > 0) {
            if (((k + BK) & (STEP - 1)) == 0) {
#pragma unroll
                for (int i = 0; i < A; i++) {
#pragma unroll
                    for (int j = 0; j < B; j++) {
                        sum[i][j] += acc[i][j];
                        acc[i][j] = F8{};
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < A; i++) {
#pragma unroll
        for (int j = 0; j < B; j++) {
#pragma unroll
            for (int e = 0; e < 8; e++) {
                int m = m0 + mm + 16 * i + 2 * e + hi;
                if (m < rows) y[m * N + n0 + nn + 16 * j + lo] = STEP > 0 ? sum[i][j][e] : acc[i][j][e];
            }
        }
    }
}

static bool down(const uint16_t* x, const uint16_t* w, float* o, int rows, int k, int dl, hipStream_t stream) {
    kpanel<128, 256, 32, 64, 64, 128, 1><<<(rows + 127) / 128, 512, 0, stream>>>(x, w, o, rows, k, 256, dl);
    return hipGetLastError() == hipSuccess;
}
} // namespace wide_bf16
// Included inside strata::prefill by gemm.cu for the gfx1151 Qwen4 build.
// HC down projects 8192 BF16 features to 256 FP32 values. For the tested
// shapes, rocBLAS 5.5.0.cd957402 starts the reduction 128 elements
// later for each 64 output columns, wrapping at K. A K=0 start for every
// column or a reduction over WMMA partials changes the answer.
namespace {
using DownX = uint32_t __attribute__((ext_vector_type(4), may_alias));
using DownW = uint32_t __attribute__((ext_vector_type(2), may_alias));
using Down4 = float __attribute__((ext_vector_type(4), may_alias));

template <int k, int ld>
__global__ void __launch_bounds__(256) halo_down_tile(const uint16_t* __restrict__ x,
                                                      const uint16_t* __restrict__ w, float* __restrict__ y, int rows, int cols) {
    const int tid = threadIdx.x;
    // Two neighbouring blocks reuse one weight stripe. A group of eight
    // blocks consumes the same 256 input rows across all four stripes.
    const int row = (blockIdx.x % 2 + 2 * blockIdx.y) * 128;
    const int stripe = blockIdx.x / 2, col = stripe * 64;
    const int xi = tid % 128, wi = tid % 64;
    const int xo = tid / 128 * 8, wo = tid / 64 * 4;
    // All lanes must reach the barriers even in the final partial tile.
    x += min(row + xi, rows - 1) * ld + xo;
    w += (col + wi) * k + wo;
    __shared__ __align__(16) float sx[16][128];
    __shared__ __align__(16) float sw[16][64];

    // 256 lanes share a 128 x 64 tile. Each lane owns two groups of
    // four rows, four adjacent columns and one accumulator per result.
    const int m = tid / 16 * 4, n = tid % 16 * 4;
    const int start = stripe * 128;
    auto rx = *reinterpret_cast<const DownX*>(x + start);
    auto rw = *reinterpret_cast<const DownW*>(w + start);
    float sum[8][4] = {};
    for (int it = 0; it < k; it += 16) {
        if (it) __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sx[xo + 2 * j][xi] = __uint_as_float(rx[j] << 16);
            sx[xo + 2 * j + 1][xi] = __uint_as_float(rx[j] & 0xffff0000u);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sw[wo + 2 * j][wi] = __uint_as_float(rw[j] << 16);
            sw[wo + 2 * j + 1][wi] = __uint_as_float(rw[j] & 0xffff0000u);
        }
        __syncthreads();
        // The last prefetch wraps to the initial, valid block. Keeping the
        // loop branch-free here avoids an extra dependency on the loads.
        const int next = (it + 16 + start) & (k - 1);
        rx = *reinterpret_cast<const DownX*>(x + next);
        rw = *reinterpret_cast<const DownW*>(w + next);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const auto b = *reinterpret_cast<const Down4*>(&sw[p][n]);
#pragma unroll
            for (int group = 0; group < 2; ++group) {
                const auto a = *reinterpret_cast<const Down4*>(&sx[p][m + group * 64]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        auto& v = sum[group * 4 + i][j];
                        v = __fmaf_rn(a[i], b[j], v);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row + m + i % 4 + (i / 4) * 64;
        if (r < rows)
            *reinterpret_cast<Down4*>(y + r * cols + col + n) = Down4{sum[i][0], sum[i][1], sum[i][2], sum[i][3]};
    }
}

// Fast path for the 8,192-wide HC projection. One thread holds an 8x8
// patch and one workgroup covers 64x64. Stage 32 terms of the dot product
// together, keeping the column-dependent rotation and sequential FP32 FMAs.
// A group of eight row tiles walks the four adjacent weight stripes.
template <int k, int ld>
__global__ void __launch_bounds__(64)
    halo_down_64(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int rows, int cols) {
    const int t = threadIdx.x;
    const int row = ((blockIdx.x & 7) + blockIdx.y * 8) * 64;
    const int stripe = blockIdx.x / 8;
    const int col = stripe * 64;
    const int start = stripe * 128;
    const int i0 = 4 * (t / 8), j0 = 4 * (t & 7);
    x += min(row + t, rows - 1) * ld;
    w += (col + t) * k;
    __shared__ __align__(16) float sx[32][64], sw[32][64];
    DownX ax[4], aw[4];
    float sum[8][8] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ax[j] = *reinterpret_cast<const DownX*>(x + start + 8 * j);
        aw[j] = *reinterpret_cast<const DownX*>(w + start + 8 * j);
    }
#pragma unroll 1
    for (int u = 0; u < k; u += 32) {
        if (u) __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = 8 * j + 2 * i;
                sx[p][t] = __uint_as_float(ax[j][i] << 16);
                sx[p + 1][t] = __uint_as_float(ax[j][i] & 0xffff0000u);
                sw[p][t] = __uint_as_float(aw[j][i] << 16);
                sw[p + 1][t] = __uint_as_float(aw[j][i] & 0xffff0000u);
            }
        }
        __syncthreads();
        const int next = (u + 32 + start) & (k - 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ax[j] = *reinterpret_cast<const DownX*>(x + next + 8 * j);
            aw[j] = *reinterpret_cast<const DownX*>(w + next + 8 * j);
        }
#pragma unroll
        for (int p = 0; p < 32; ++p) {
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const auto b = *reinterpret_cast<const Down4*>(&sw[p][j0 + jj * 32]);
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
                    const auto a = *reinterpret_cast<const Down4*>(&sx[p][i0 + ii * 32]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            auto& v = sum[ii * 4 + i][jj * 4 + j];
                            v = __fmaf_rn(a[i], b[j], v);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int dst = row + i0 + i % 4 + i / 4 * 32;
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
            if (dst < rows)
                *reinterpret_cast<Down4*>(y + dst * cols + col + j0 + j / 4 * 32) =
                    Down4{sum[i][j], sum[i][j + 1], sum[i][j + 2], sum[i][j + 3]};
        }
    }
}
}  // namespace

int Gemm::halo_down_mode() {
    static const int mode = halo_projection_mode(std::getenv("STRATA_HALO_Q4_DOWN_EXACT"), "HC down");
    return mode;
}

Gemm::Projection Gemm::halo_down(const uint16_t* x, int64_t ld, const uint16_t* w, float* y,
                                 int64_t t, int64_t n, int64_t k, std::string& err) {
    const int mode = halo_down_mode();
    // The full chunk, a 4K read with seven tail tokens held back, and a
    // 1K chunk each need their own check. Other T may use a different order.
    const int shape = t == 4096                                   ? 1
                      : t == 4089                                 ? 2
                      : t == 1024                                 ? 4
                      : t == 8192                                 ? 8
                      : t == 8185                                 ? 16
                      : t == 16384                                ? 32
                      : t == 16377                                ? 64
                      : t == 12288                                ? 128
                      : t == 12281                                ? 256
                      : t >= 20480 && t <= 32768 && t % 4096 == 0 ? 1 << (int(t / 4096) + 4)
                                                                  : 0;
    if (mode && !f16_io_ && x && w && y && t >= 1024 && t <= 32768 && ld == 8192 && ::strata::core::halo_q4_wide() &&
        n == 256 && k == 8192 && !((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 15u)) {
        if (!wide_bf16::down(x, w, y, t, k, ld, static_cast<hipStream_t>(stream_))) {
            err = "prefill: HIP wide projection launch failed";
            return Projection::error;
        }
        return Projection::ready;
    }
    if (mode && !f16_io_ && x && w && y && t >= 4089 && t <= 32768 && ((-t) & 4095) <= 7 && ::strata::core::halo_q4_wide() &&
        ld == 8256 && n == 256 && k == 8192 && !((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 15u)) {
        if (!wide_bf16::down(x, w, y, t, k, ld, static_cast<hipStream_t>(stream_))) {
            err = "prefill: HIP wide projection launch failed";
            return Projection::error;
        }
        return Projection::ready;
    }
    if (!mode || !shape || down_check_ < 0 || f16_io_ || !x || !w || !y || ld != 8256 ||
        n != 256 || k != 8192 || ((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 15u))
        return Projection::skip;
    auto stream = static_cast<hipStream_t>(stream_);
    const bool check = mode == 2 || !(down_check_ & shape);
    const size_t count = size_t(t) * 256;
    std::vector<float> want;
    if (check) {
        hipStreamCaptureStatus capture{};
        if (const auto rc = hipStreamIsCapturing(stream, &capture); rc != hipSuccess) {
            err = std::string("prefill: HIP capture query for HC down: ") + hipGetErrorString(rc);
            return Projection::error;
        }
        if (capture != hipStreamCaptureStatusNone) return Projection::skip;
#if defined(STRATA_HIPBLASLT_AVAILABLE)
        if (hipblaslt_solution_for(hipblaslt_state_, hipblaslt::InputType::bf16, t, n, k, n, 0.0f) >= 0)
            return Projection::skip;
#endif
        // Check the library on the actual inputs. Use Y twice to avoid
        // reserving another device buffer for the lifetime of the worker.
        want.resize(count);
        bf16(x, w, y, t, n, k, n, 0.0f, ld);
        auto rc = hipMemcpyAsync(want.data(), y, count * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (rc == hipSuccess) rc = hipStreamSynchronize(stream);
        if (rc != hipSuccess) {
            err = std::string("prefill: HIP reference for HC down: ") + hipGetErrorString(rc);
            return Projection::error;
        }
    }
    if (t >= 4089)
        halo_down_64<8192, 8256><<<dim3(32, (int(t) + 511) / 512), 64, 0, stream>>>(x, w, y, int(t), 256);
    else
        halo_down_tile<8192, 8256><<<dim3(8, (int(t) + 255) / 256), 256, 0, stream>>>(x, w, y, int(t), 256);
    if (const auto rc = hipGetLastError(); rc != hipSuccess) {
        err = std::string("prefill: HIP launch for HC down: ") + hipGetErrorString(rc);
        return Projection::error;
    }
    if (check) {
        std::vector<float> got(count);
        auto rc = hipMemcpyAsync(got.data(), y, count * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (rc == hipSuccess) rc = hipStreamSynchronize(stream);
        if (rc != hipSuccess) {
            err = std::string("prefill: HIP check for HC down: ") + hipGetErrorString(rc);
            return Projection::error;
        }
        size_t diff = 0;
        for (size_t i = 0; i < count; ++i) diff += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
        std::fprintf(stderr, "strata halo_down_check T=%d ld=8256 mode=%d differing_values=%zu/%zu%s\n",
                     int(t), mode, diff, count, diff ? " DISABLED, using the library" : "");
        down_check_ = diff ? -1 : (down_check_ | shape);
        if (diff) return Projection::skip;  // Caller must overwrite Y using the normal path.
    }
    return Projection::ready;
}

bool halo_pair_ab(const uint16_t* x, const uint16_t* w, const uint16_t* b, float* ab, int t, void* stream) {
    if (!::strata::core::halo_q4_wide() || t < 4089 || t > 32768 || (-t & 4095) > 7) return false;
    auto cs = static_cast<hipStream_t>(stream);
    wide_bf16::kpanel<128, 64, 32, 32, 64, 128, 9><<<(t + 127) / 128, 256, 0, cs>>>(x, w, ab, t, 2048, 64, 2048, b);
    return hipGetLastError() == hipSuccess;
}
