// Included inside strata::prefill with the other gfx1151 projection paths.
// For 2,048 BF16 features, the reference routes one and 32 columns to the
// 128-column GSU3 solution. Preserve all three sums and their final order.
// A shared expert gate needs one result per row. The two SSM projections
// each fill one 32-column half of a 64-column destination.
namespace {
namespace halo_gate {
using V4 = uint32_t __attribute__((ext_vector_type(4), may_alias));
using Vec = float __attribute__((ext_vector_type(4), may_alias));
template <bool Packed = false>
__global__ void single(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ out, int rows) {
    __shared__ float part[2][64];
    int row = threadIdx.x / 3, z = threadIdx.x % 3, t = blockIdx.x * 64 + row;
    const uint16_t* a = x + min(t, rows - 1) * 2048;
    float v = 0;
#pragma unroll 2
    for (int k = z * 16; k < 2048; k += 48) {
#pragma unroll
        for (int p = 0; p < 16; p += 8) {
            V4 xx = *(const V4*)(Packed ? x + (k / 64) * rows * 64 + min(t, rows - 1) * 64 + (k & 63) + p : a + k + p),
               ww = *(const V4*)(w + k + p);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v = __fmaf_rn(__uint_as_float(xx[j] << 16), __uint_as_float(ww[j] << 16), v);
                v = __fmaf_rn(__uint_as_float(xx[j] & 0xffff0000u), __uint_as_float(ww[j] & 0xffff0000u), v);
            }
        }
    }
    if (z < 2) part[z][row] = v;
    __syncthreads();
    if (z == 2 && t < rows) out[t] = __fadd_rn(__fadd_rn(part[0][row], part[1][row]), v);
}
__global__ void __launch_bounds__(192)
    gates(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ out, int rows) {
    __shared__ union {
        struct {
            float sx[3][16][64], sw[3][16][32];
        } tile;
        float part[2][64][32];
    } s;
    int lane = threadIdx.x % 64, z = threadIdx.x / 64, base = blockIdx.x * 64;
    int m = lane / 4 * 4, n = lane % 4 * 8;
    const auto* a = x + min(base + lane, rows - 1) * 2048;
    const auto* b = w + (lane % 32) * 2048 + (lane / 32) * 8;
    float v[4][8] = {};
    V4 xx0 = *(const V4*)(a + z * 16), xx1 = *(const V4*)(a + z * 16 + 8), ww = *(const V4*)(b + z * 16);
#pragma unroll 1
    for (int k = 0; k < 2048; k += 48) {
        if (k) __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            s.tile.sx[z][2 * i][lane] = __uint_as_float(xx0[i] << 16);
            s.tile.sx[z][2 * i + 1][lane] = __uint_as_float(xx0[i] & 0xffff0000u);
            s.tile.sx[z][2 * i + 8][lane] = __uint_as_float(xx1[i] << 16);
            s.tile.sx[z][2 * i + 9][lane] = __uint_as_float(xx1[i] & 0xffff0000u);
            s.tile.sw[z][2 * i + 8 * (lane / 32)][lane % 32] = __uint_as_float(ww[i] << 16);
            s.tile.sw[z][2 * i + 1 + 8 * (lane / 32)][lane % 32] = __uint_as_float(ww[i] & 0xffff0000u);
        }
        __syncthreads();
        int next = min(2032, k + 48 + z * 16);
        xx0 = *(const V4*)(a + next);
        xx1 = *(const V4*)(a + next + 8);
        ww = *(const V4*)(b + next);
        if (k + z * 16 < 2048) {
#pragma unroll
            for (int p = 0; p < 16; p++) {
                const Vec xv = *(const Vec*)(&s.tile.sx[z][p][m]);
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const Vec wv = *(const Vec*)(&s.tile.sw[z][p][n + 4 * j]);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
#pragma unroll
                        for (int q = 0; q < 4; q++) v[i][j * 4 + q] = __fmaf_rn(xv[i], wv[q], v[i][j * 4 + q]);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (z < 2) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < 8; j++) s.part[z][m + i][n + j] = v[i][j];
        }
    }
    __syncthreads();
    if (z == 2) {
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (base + m + i < rows) {
#pragma unroll
                for (int j = 0; j < 8; j++)
                    out[(base + m + i) * 64 + n + j] = __fadd_rn(__fadd_rn(s.part[0][m + i][n + j], s.part[1][m + i][n + j]), v[i][j]);
            }
    }
}

// An id is assigned only to a measured shape. The wider projections use the
// 64-column reduction order already used by HC down, with a shorter K.
int index(int64_t rows, int64_t cols, int64_t stride) {
    const int r = rows == 1024                                           ? 0
                  : rows == 2048                                         ? 1
                  : rows == 3072                                         ? 2
                  : rows >= 4089 && rows <= 32768 && (-rows & 4095) <= 7 ? 2 + int((rows + 4095) / 4096)
                                                                         : -1;
    if (r < 0 || stride != (cols == 32 ? 64 : cols)) return -1;
    const int c = cols == 1 ? 0 : cols == 32 ? 1 : cols == 128 ? 2 : cols == 256 ? 3 : cols == 512 ? 4 : -1;
    return c < 0 ? -1 : 5 * r + c;
}

__global__ void same_bits(const float* __restrict__ want, const float* __restrict__ got, int n, int stride, int count,
                          unsigned* differs) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count && __float_as_uint(want[i]) != __float_as_uint(got[(i / n) * stride + i % n])) atomicExch(differs, 1u);
}
// The reference sees conventional rows, independently of the tiled dot product.
__global__ void panel_to_linear(const uint4* __restrict__ panels, uint4* __restrict__ rows, int t) {
    const int v = threadIdx.x;
    rows[blockIdx.x * 256 + v] = panels[((v >> 3) * t + blockIdx.x) * 8 + (v & 7)];
}
template <bool Packed = false, class Library>
bool run(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t stride, hipStream_t stream,
         uint64_t* checks, uint64_t* skips, Library&& library) {
    static const int mode = halo_projection_mode(std::getenv("STRATA_HALO_Q4_GATES"), "Qwen4 gates");
    if (!mode || !x || !w || !y || ((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 15u)) return false;
    // The wide profile uses 128-term BF16 partial sums, accumulated in FP32.
    // These have their own FP64 tests. They do not claim rocBLAS bit parity.
    if (!Packed && mode == 1 && ::strata::core::halo_q4_wide() && t >= 4089 && t <= 32768 && (-t & 4095) <= 7 &&
        (n == 32 || n == 128 || n == 256 || n == 512 || n == 2048) && stride == (n == 32 ? 64 : n)) {
        if (n == 32)
            wide_bf16::kpanel<128, 32, 32, 32, 64, 128, 1><<<(t + 127) / 128, 128, 0, stream>>>(x, w, y, t, 2048, 64, 2048);
        else if (n == 128)
            wide_bf16::kpanel<128, 128, 32, 64, 64, 128, 1><<<(t + 127) / 128, 256, 0, stream>>>(x, w, y, t, 2048, 128, 2048);
        else
            wide_bf16::kpanel<128, 256, 32, 64, 64, 128, 1>
                <<<dim3((t + 127) / 128, n / 256), 512, 0, stream>>>(x, w, y, t, 2048, n, 2048);
        if (hipGetLastError() != hipSuccess) return false;
        return true;
    }
    const int id = index(t, n, stride);
    if (id < 0 || id >= 64) return false;
    const int tail = t < 4089 ? 0 : int((-t) & 4095);
    uint64_t& checked = checks[tail];
    uint64_t& skipped = skips[tail];
    const uint64_t bit = uint64_t{1} << id;
    if (skipped & bit) return false;
    const bool check = mode == 2 || !(checked & bit);
    std::vector<float> want;
    float* ref = nullptr;
    unsigned* mismatch = nullptr;
    const int count = (int)(t * n);
    auto require = [](hipError_t err) {
        if (err != hipSuccess) {
            std::fprintf(stderr, "prefill: HIP gate projection: %s\n", hipGetErrorString(err));
            std::exit(1);
        }
    };
    auto read = [&](std::vector<float>& values) {
        values.resize(size_t(t) * n);
        // Stride 64 can have Y pointing at column 32. Only copy the live half.
        require(hipMemcpy2DAsync(values.data(), n * sizeof(float), y, stride * sizeof(float), n * sizeof(float), t,
                                 hipMemcpyDeviceToHost, stream));
        require(hipStreamSynchronize(stream));
    };
    if (check) {
        hipStreamCaptureStatus capture{};
        require(hipStreamIsCapturing(stream, &capture));
        if (capture != hipStreamCaptureStatusNone) return false;
        library();
        if (t >= 4089 && ::strata::core::halo_q4_wide() &&
            hipMalloc(reinterpret_cast<void**>(&ref), (count + 1) * sizeof(float)) == hipSuccess) {
            mismatch = reinterpret_cast<unsigned*>(ref + count);
            require(hipMemsetAsync(mismatch, 0, sizeof(unsigned), stream));
            require(hipMemcpy2DAsync(ref, n * sizeof(float), y, stride * sizeof(float), n * sizeof(float), t,
                                     hipMemcpyDeviceToDevice, stream));
        } else
            read(want);
    }
    const int blocks = (int(t) + 63) / 64;
    if (n == 1)
        single<Packed><<<blocks, 192, 0, stream>>>(x, w, y, int(t));
    else if (n == 32)
        gates<<<blocks, 192, 0, stream>>>(x, w, y, int(t));
    else if (t >= 4089)
        halo_down_64<2048, 2048><<<dim3(8 * int(n) / 64, (int(t) + 511) / 512), 64, 0, stream>>>(x, w, y, int(t), int(n));
    else
        halo_down_tile<2048, 2048><<<dim3(2 * int(n) / 64, (int(t) + 255) / 256), 256, 0, stream>>>(x, w, y, int(t), int(n));
    require(hipGetLastError());
    if (check) {
        bool match = false;
        if (ref) {
            same_bits<<<(count + 255) / 256, 256, 0, stream>>>(ref, y, (int)n, (int)stride, count, mismatch);
            require(hipGetLastError());
            unsigned diff = 1;
            require(hipMemcpyAsync(&diff, mismatch, sizeof(unsigned), hipMemcpyDeviceToHost, stream));
            require(hipStreamSynchronize(stream));
            require(hipFree(ref));
            match = !diff;
        } else {
            std::vector<float> got;
            read(got);
            match = !std::memcmp(want.data(), got.data(), got.size() * sizeof(float));
        }
        std::fprintf(stderr, "strata: Halo gate T=%d N=%d tested %zu FP32 values: %s\n", int(t), int(n), size_t(count),
                     match ? "matched" : "mismatch, reverting shape to rocBLAS");
        if (!match) {
            skipped |= bit;
            return false;
        }
        checked |= bit;
    }
    return true;
}
} // namespace halo_gate
} // namespace
bool halo_router_panel(const uint16_t* x, const uint16_t* w, float* o, int t, void* stream) {
    wide_bf16::kpanel<128, 256, 64, 32, 64, 128, 3>
        <<<(t + 127) / 128, 512, 0, (hipStream_t)stream>>>(x, w, o, t, 2048, 256, 2048);
    return hipGetLastError() == hipSuccess;
}
bool Gemm::halo_single_panel(const uint16_t* x, const uint16_t* w, float* out, int t, uint16_t* flat) {
    const auto stream = static_cast<hipStream_t>(stream_);
    if (!x || !w || !out || !flat || t < 1 || t > 32768) return false;
    auto reference = [&] {
        halo_gate::panel_to_linear<<<t, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(flat), t);
        const float alpha = 1.f, beta = 0.f;
        ck(cublasGemmEx((cublasHandle_t)handle_, CUBLAS_OP_T, CUBLAS_OP_N, 1, t, 2048, &alpha, w, CUDA_R_16BF, 2048, flat,
                        CUDA_R_16BF, 2048, &beta, out, CUDA_R_32F, 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
           "cublasGemmEx");
        STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
    };
    if (!halo_gate::run<true>(x, w, out, t, 1, 1, stream, panel_checked_, panel_skipped_, reference)) reference();
    return hipGetLastError() == hipSuccess;
}
