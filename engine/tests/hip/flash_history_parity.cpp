// Compare the batched Flash-Next history with the ordinary step/commit calls.
// The last 12 state slots belong to the repeated part of the two-pass model.
#include <hip/hip_runtime.h>
#include "strata/kernels/halo_history.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {
void require(hipError_t err) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP error %s\n", hipGetErrorString(err));
        std::exit(1);
    }
}

template<class T>
struct Buffer {
    T* p = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n * sizeof(T)) {
        require(hipMalloc(reinterpret_cast<void**>(&p), bytes));
        require(hipMemset(p, 0, bytes));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { require(hipFree(p)); }
    void copy(const Buffer& other) { require(hipMemcpy(p, other.p, bytes, hipMemcpyDeviceToDevice)); }
};

void fill(Buffer<float>& b, std::mt19937& rng, float low, float high) {
    std::vector<float> values(b.bytes / sizeof(float));
    std::uniform_real_distribution<float> random(low, high);
    for (float& x : values) x = random(rng);
    require(hipMemcpy(b.p, values.data(), b.bytes, hipMemcpyHostToDevice));
}

void compare(const char* item, int width, int keep, const void* a, const void* b, size_t bytes) {
    std::vector<unsigned char> expected(bytes), actual(bytes);
    require(hipMemcpy(expected.data(), a, bytes, hipMemcpyDeviceToHost));
    require(hipMemcpy(actual.data(), b, bytes, hipMemcpyDeviceToHost));
    if (expected != actual) {
        const auto first = std::mismatch(expected.begin(), expected.end(), actual.begin()).first;
        std::fprintf(stderr, "%s width %d keep %d differs at byte %zu\n", item, width, keep, size_t(first - expected.begin()));
        std::exit(1);
    }
}
} // namespace

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    strata::core::flash::enabled = true;
    static_assert(kHistoryLayers == 48 && kHistoryHeads == 48);
    constexpr int L = kHistoryLayers, V = kHistoryHeads, K = 16, D = 128, T = 8;
    constexpr int width = V * D, channels = (2 * K + V) * D, matrix = width * D;
    constexpr int stride = matrix + 3 * channels, step = T * width;
    Buffer<float> reference(L * stride), pending(L * stride), snapshot(L * stride);
    Buffer<HaloHistory> history(L * V), mirror(L * V);
    Buffer<float> h(L * T * channels), qkv(L * T * channels), gate(L * T * V);
    Buffer<float> beta(L * T * V), gamma(D), z(L * step), delta(L * step), y(L * step), fast(L * step);
    Buffer<uint8_t> xq(L * step / 32 * 36), packed(L * step / 32 * 36);
    Buffer<int32_t> keep(1);
    std::mt19937 rng(1731);
    fill(reference, rng, -0.02f, 0.02f);
    pending.copy(reference);
    fill(h, rng, -0.1f, 0.1f);
    fill(qkv, rng, -1.0f, 1.0f);
    fill(gate, rng, -0.3f, -0.01f);
    fill(beta, rng, 0.1f, 0.9f);
    fill(gamma, rng, 0.5f, 1.5f);
    fill(z, rng, -3.0f, 3.0f);
    // Exercise full acceptance, rejection at several offsets, an empty
    // commit, and 7 old updates + 8 new ones just before materialisation.
    const int schedule[][2] = {{7,7}, {8,8}, {2,1}, {3,0}, {1,1}, {4,2}, {5,3}, {6,5}, {8,1}, {7,6}, {1,1}};
    for (const auto& pair : schedule) {
        const int n = pair[0], k = pair[1];
        require(hipMemcpy(keep.p, &k, sizeof(k), hipMemcpyHostToDevice));
        for (int l = 0; l < L; ++l) {
            const auto* input = h.p + l * T * channels;
            const auto* gates = gate.p + l * T * V;
            const auto* betas = beta.p + l * T * V;
            auto* state = reference.p + l * stride;
            int base = l * step, q = base / 32 * 36;
            gdn_step_norm_multi(state, input, channels, gates, betas, z.p + base, gamma.p, 1e-6f,
                                y.p + base, K, V, n, nullptr, nullptr, 0, xq.p + q);
            flash_history_verify(pending.p + l * stride, input, gates, betas, fast.p + base, n, delta.p + base,
                                 z.p + base, gamma.p, 1e-6f, packed.p + q, history.p + l * V, nullptr);
        }
        compare("FP32", n, k, y.p, fast.p, y.bytes);
        compare("Q8_1", n, k, xq.p, packed.p, xq.bytes);
        if (k) {
            for (int l = 0; l < L; ++l) {
                auto* state = reference.p + l * stride;
                gdn_step_norm_multi(state, h.p + l * T * channels, channels, gate.p + l * T * V, beta.p + l * T * V,
                                    z.p + l * step, gamma.p, 1e-6f, y.p + l * step, K, V, n, keep.p, nullptr);
                gdn_conv_commit(state + matrix, qkv.p + l * T * channels, channels, keep.p, nullptr);
            }
        }
        flash_history_accept(pending.p, stride, qkv.p, h.p, gate.p, delta.p, T, keep.p, history.p, nullptr);
        snapshot.copy(pending);
        mirror.copy(history);
        halo_history_finish(snapshot.p, stride, mirror.p, L, nullptr);
        compare("state and convolution", n, k, reference.p, snapshot.p, reference.bytes);
        require(hipMemset(y.p, 0, y.bytes));
        require(hipMemset(fast.p, 0, fast.bytes));
    }
    std::puts("Flash-Next T2 history matches eager FP32, Q8_1, recurrent and convolution states");
}
