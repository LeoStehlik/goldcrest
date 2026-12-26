#include "loop.hpp"
#include <hip/hip_runtime.h>
#include <stdexcept>

namespace gufo::models::muse_glimmer::rocm::loop {
namespace {
constexpr int threads = 256;
constexpr float eps = 1e-6F;

void Check() {
    if (const auto rc = hipGetLastError(); rc != hipSuccess)
        throw std::runtime_error(std::string("loop HIP ") + hipGetErrorString(rc));
}

__device__ float Sum(float value, float *scratch) {
    // All callers launch full wave32 groups. A second barrier protects scratch reuse.
    const int tid = threadIdx.x, lane = tid % 32;
    for (int d = 16; d; d >>= 1) value += __shfl_down(value, d, 32);
    if (!lane) scratch[tid / 32] = value;
    __syncthreads();
    float result = lane < threads / 32 ? scratch[lane] : 0.F;
    __syncthreads();
    for (int d = threads / 64; d; d >>= 1) result += __shfl_down(result, d, 32);
    return __shfl(result, 0, 32);
}

__device__ float RMS(const float *row, float epsilon, float *scratch) {
    float sum = 0.F;
    for (int j = threadIdx.x; j < H; j += threads) sum += row[j] * row[j];
    return sqrtf(Sum(sum, scratch) / H + epsilon);
}

__global__ void NormRows(const float *x, const float *gain, float epsilon, float *out, int stride) {
    __shared__ float scratch[threads / 32];
    x += blockIdx.x * H;
    out += blockIdx.x * stride;
    const auto rms = RMS(x, epsilon, scratch);
    for (int j = threadIdx.x; j < H; j += threads) out[j] = (x[j] / rms) * gain[j];
}

__global__ void SiluRows(const float *gate, const float *up, float *out, int n) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n) out[i] = (gate[i] / (1.F + expf(-gate[i]))) * up[i];
}

// Each block computes a single coordinate of A*x. Small widths use one wave per partial.
template<int rank>
__global__ void ReduceRank(const float *x, const float *a, int width, float *latent,
                           const float *pass, const float *rem) {
    __shared__ float scratch[threads / 32];
    const unsigned i = blockIdx.x, r = i % rank;
    const float *row = x + (i / rank) * width, *coeff = a + r * width;
    float sum = 0.F;
    for (int j = threadIdx.x; j < width; j += threads) sum += row[j] * coeff[j];
    sum = Sum(sum, scratch);
    if (threadIdx.x == 0) latent[i] = pass ? sum * (1.F + pass[r] + rem[r]) : sum;
}

// Consecutive threads cover consecutive projection outputs.
template<int rank>
__global__ void ExpandRank(const float *latent, const float *b, int width, float *out) {
    const int j = blockIdx.x * threads + threadIdx.x;
    if (j >= width) return;
    const int row = blockIdx.y;
    float sum = 0.F;
#pragma unroll
    for (int r = 0; r < rank; ++r) sum += latent[row * rank + r] * b[j * rank + r];
    if constexpr (rank == 16)
        out[row * width + j] += 2.F * sum; // alpha 32 / rank 16
    else
        out[row * width + j] = sum;
}

__device__ float Weight(Gate g, int i) { return tanhf(g.base[i] + g.pass[i] + g.rem[i]); }

__global__ void Combine(Transition t, Work w, float *x) {
    __shared__ float scratch[threads / 32];
    const int offset = blockIdx.x * H;
    const bool entry = t.anchor_norm != nullptr;
    x += offset;
    const float *base = entry ? w.saved + offset : x;
    const float *delta = w.delta + offset;
    const float *ns = w.input + (entry ? 2 : 1) * offset;
    const float rms = RMS(base, eps, scratch);
    const float state_ratio = entry ? rms / RMS(ns, eps, scratch) : 1.F;
    const float delta_ratio = rms / RMS(delta, eps, scratch);
    for (int i = threadIdx.x; i < H; i += threads) {
        const float u = base[i];
        const float residual = entry ? (ns[i] * state_ratio - u) : u;
        x[i] = u + Weight(t.residual, i) * residual + Weight(t.delta, i) * (delta[i] * delta_ratio);
    }
}
} // namespace

void Normalize(const float *x, const float *gain, float epsilon, float *out, unsigned rows,
               hipStream_t stream) {
    NormRows<<<rows, threads, 0, stream>>>(x, gain, epsilon, out, H);
    Check();
}

void SwiGLU(const float *gate, const float *up, float *out, unsigned rows, hipStream_t stream) {
    const int n = rows * FF;
    SiluRows<<<(n + threads - 1) / threads, threads, 0, stream>>>(gate, up, out, n);
    Check();
}

void Project(const Weights &w, const float *x, float *out, float *rank, unsigned rows,
             hipStream_t stream) {
    ReduceRank<16><<<rows * 16, threads, 0, stream>>>(x, w.a, w.input, rank, w.pass, w.rem);
    Check();
    const dim3 grid((w.output + threads - 1) / threads, rows);
    ExpandRank<16><<<grid, threads, 0, stream>>>(rank, w.b, w.output, out);
    Check();
}

void Enter(const Transition &t, Work w, float *x, unsigned rows, hipStream_t stream) {
    const int width = t.anchor_norm ? H * 2 : H;
    NormRows<<<rows, threads, 0, stream>>>(w.prev, t.norm, eps, w.input, width);
    Check();
    if (t.anchor_norm) {
        NormRows<<<rows, threads, 0, stream>>>(w.saved, t.anchor_norm, eps, w.input + H, width);
        Check();
    }
    ReduceRank<32><<<rows * 32, threads, 0, stream>>>(w.input, t.a, width, w.rank, nullptr, nullptr);
    Check();
    const dim3 grid((H + threads - 1) / threads, rows);
    ExpandRank<32><<<grid, threads, 0, stream>>>(w.rank, t.b, H, w.delta);
    Check();
    Combine<<<rows, threads, 0, stream>>>(t, w, x);
    Check();
}
} // namespace gufo::models::muse_glimmer::rocm::loop
