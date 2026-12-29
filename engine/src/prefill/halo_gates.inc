// Included inside strata::prefill with the other gfx1151 projection paths.
// For 2,048 BF16 features, the reference routes one and 32 columns to the
// 128-column GSU3 solution. Preserve all three sums and their final order.
// A shared expert gate needs one result per row. The two SSM projections
// each fill one 32-column half of a 64-column destination.
namespace {
namespace halo_gate {
using V4 = uint32_t __attribute__((ext_vector_type(4), may_alias));
using Vec = float __attribute__((ext_vector_type(4), may_alias));
__global__ void single(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ out, int rows) {
    __shared__ float part[2][64];
    int row = threadIdx.x / 3, z = threadIdx.x % 3, t = blockIdx.x * 64 + row;
    const uint16_t* a = x + min(t, rows - 1) * 2048;
    float v = 0;
#pragma unroll 2
    for (int k = z * 16; k < 2048; k += 48) {
#pragma unroll
        for (int p = 0; p < 16; p += 8) {
            V4 xx = *(const V4*)(a + k + p), ww = *(const V4*)(w + k + p);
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
    const int r = rows == 4096 ? 0 : rows == 4089 ? 1 : rows == 1024 ? 2 : rows == 2048 ? 3 : rows == 3072 ? 4 : -1;
    if (r < 0 || stride != (cols == 32 ? 64 : cols)) return -1;
    const int c = cols == 1 ? 0 : cols == 32 ? 1 : cols == 128 ? 2 : cols == 256 ? 3 : cols == 512 ? 4 : -1;
    return c < 0 ? -1 : 5 * r + c;
}

template <class Library>
bool run(const uint16_t* x, const uint16_t* w, float* y, int64_t t, int64_t n, int64_t stride, hipStream_t stream, unsigned& checked,
         unsigned& skipped, Library&& library) {
    static const int mode = halo_projection_mode(std::getenv("STRATA_HALO_Q4_GATES"), "Qwen4 gates");
    if (!mode || !x || !w || !y || ((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 15u)) return false;
    int id = index(t, n, stride);
    if (id < 0) return false;
    unsigned bit = 1u << id;
    if (skipped & bit) return false;
    const bool check = mode == 2 || !(checked & bit);
    std::vector<float> want;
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
        read(want);
    }
    const int blocks = (int(t) + 63) / 64;
    if (n == 1)
        single<<<blocks, 192, 0, stream>>>(x, w, y, int(t));
    else if (n == 32)
        gates<<<blocks, 192, 0, stream>>>(x, w, y, int(t));
    else
        halo_down_tile<2048, 2048><<<dim3(2 * int(n) / 64, (int(t) + 255) / 256), 256, 0, stream>>>(x, w, y, int(t), int(n));
    require(hipGetLastError());
    if (check) {
        std::vector<float> got;
        read(got);
        bool match = !std::memcmp(want.data(), got.data(), got.size() * sizeof(float));
        std::fprintf(stderr, "strata: Halo gate T=%d N=%d tested %zu FP32 values: %s\n", int(t), int(n), got.size(),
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
