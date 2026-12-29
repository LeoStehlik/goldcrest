// Qwen4 expert prompt projection, same input blocks and pointer order as the
// serving engine. Compare both intermediate codes/scales and final FP32 bits.
#include "strata/prefill/halo_q8.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define REQUIRE(c)                                                                                                                    \
    do {                                                                                                                              \
        if (!(c)) {                                                                                                                   \
            std::fprintf(stderr, "%d: %s\n", __LINE__, #c);                                                                           \
            std::exit(1);                                                                                                             \
        }                                                                                                                             \
    } while (0)
#define GPU(c) REQUIRE((c) == hipSuccess)

namespace {
template <class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { GPU(hipMalloc(&p, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) {
        GPU(hipMemcpy(p, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { GPU(hipFree(p)); }
};

template <class T> bool compare(const char* label, T* left, T* right, size_t count) {
    std::vector<T> a(count), b(count);
    GPU(hipMemcpy(a.data(), left, count * sizeof(T), hipMemcpyDeviceToHost));
    GPU(hipMemcpy(b.data(), right, count * sizeof(T), hipMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
            if (bad == 0)
                std::fprintf(stderr, "%s first mismatch %zu, reference %.11g, candidate %.11g\n", label, i, double(a[i]),
                             double(b[i]));
            ++bad;
        }
    }
    std::printf(" %s=%zu/%zu", label, count - bad, count);
    return bad == 0;
}
constexpr int H = 2048, F = 512;
void run(const std::vector<int>& counts, uint8_t* blobs, size_t blob_bytes, size_t seed, int reps) {
    const auto layout = k::native_expert_layout(8, 8, H, F);
    const int groups = int(counts.size()), rows = std::accumulate(counts.begin(), counts.end(), 0);
    std::mt19937 rng(seed);
    std::vector<int> offsets(groups + 1), index(rows), token(rows);
    std::partial_sum(counts.begin(), counts.end(), offsets.begin() + 1);
    std::iota(index.begin(), index.end(), 0);
    for (auto& t : token) t = int(rng() % rows);
    token[0] = 0;
    std::vector<const uint8_t*> host_ptr;
    std::vector<unsigned long long> gpu_ptr;
    for (int i = 0; i < groups; ++i) {
        host_ptr.push_back(blobs + ((i * 7 + 1) % 16) * blob_bytes);
        gpu_ptr.push_back(reinterpret_cast<uintptr_t>(host_ptr.back()));
    }
    std::vector<float> x(size_t(rows) * H);
    for (size_t i = H; i < x.size(); ++i) x[i] = float(int(rng() % 2001) - 1000) / 1000.f;
    Buffer<int> ti(token), dst(index), off(offsets), ng(std::vector<int>{groups});
    Buffer<unsigned long long> ptr(gpu_ptr);
    Buffer<float> input(x), ref(size_t(rows) * H + 64), got(size_t(rows) * H + 64);
    size_t hsize = size_t(rows) * F / 32 * 36;
    Buffer<uint8_t> xq(size_t(rows) * H / 32 * 36), old(k::native_expert_i8_scratch_bytes(rows, groups, F)), scratch(hsize + 64);
    GPU(hipMemset(got.p, 0x55, (size_t(rows) * H + 64) * 4));
    GPU(hipMemset(scratch.p, 0x55, hsize + 64));
    GPU(hipMemset(ref.p, 0x55, (size_t(rows) * H + 64) * 4));
    k::native_expert_i8_quantize(input.p, rows, H, xq.p, nullptr);
    auto call = [&](bool wave) {
        if (wave) {
            REQUIRE(strata::prefill::halo_q8_prefill(layout, host_ptr.data(), offsets.data(), groups, ti.p, xq.p, scratch.p, got.p,
                                                     nullptr));
        } else {
            k::native_expert_i8(layout, ptr.p, off.p, ng.p, dst.p, ti.p, groups, rows, xq.p, old.p, ref.p, nullptr);
        }
    };
    if (groups == 16 && seed == 4) {
        auto accepts = [&](auto layout, const int* ends, int ne) {
            return strata::prefill::halo_q8_prefill(layout, host_ptr.data(), ends, ne, ti.p, xq.p, scratch.p, got.p, nullptr);
        };
        auto invalid = layout;
        invalid.d_type = 1;
        REQUIRE(!accepts(invalid, offsets.data(), groups));
        invalid = layout;
        invalid.up_off += 2;
        REQUIRE(!accepts(invalid, offsets.data(), groups));
        invalid = layout;
        invalid.bytes--;
        REQUIRE(!accepts(invalid, offsets.data(), groups));
        auto backwards = offsets;
        backwards[2] = backwards[1] - 1;
        REQUIRE(!accepts(layout, backwards.data(), groups));
        REQUIRE(!accepts(layout, offsets.data(), 17));
        REQUIRE(!accepts(layout, offsets.data(), 0));
        REQUIRE(!accepts(layout, nullptr, groups));
    }
    call(false);
    call(true);
    GPU(hipDeviceSynchronize());
    std::printf("rows=%d groups=%d", rows, groups);
    const bool match = compare("mid_bytes", old.p, scratch.p, hsize);
    const bool floats = compare("output", ref.p, got.p, size_t(rows) * H);
    std::array<uint8_t, 64> pad{};
    GPU(hipMemcpy(pad.data(), scratch.p + hsize, pad.size(), hipMemcpyDeviceToHost));
    for (auto v : pad) REQUIRE(v == 0x55);
    GPU(hipMemcpy(pad.data(), got.p + size_t(rows) * H, pad.size(), hipMemcpyDeviceToHost));
    for (auto v : pad) REQUIRE(v == 0x55);
    REQUIRE(match && floats);
    if (reps > 0) {
        hipEvent_t a, b;
        GPU(hipEventCreate(&a));
        GPU(hipEventCreate(&b));
        for (bool wave : {false, true}) {
            GPU(hipEventRecord(a));
            for (int i = 0; i < reps; ++i) call(wave);
            GPU(hipEventRecord(b));
            GPU(hipEventSynchronize(b));
            float ms;
            GPU(hipEventElapsedTime(&ms, a, b));
            std::printf(" %s=%.4f", wave ? "wave_ms" : "dot_ms", ms / reps);
        }
        GPU(hipEventDestroy(a));
        GPU(hipEventDestroy(b));
    }
    std::puts("");
    std::fflush(stdout);
}
} // namespace
int main(int argc, char** argv) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0) return 77;
    int reps = argc == 2 ? std::atoi(argv[1]) : 0;
    const auto layout = k::native_expert_layout(8, 8, H, F);
    const size_t size = layout.bytes;
    std::vector<uint8_t> weights(16 * size);
    std::mt19937 rng(17019);
    for (size_t j = 0; j < weights.size(); j += 34) {
        const uint16_t scale = uint16_t((rng() & 0x8000) | (0x0800u + rng() % 0x1200u));
        std::memcpy(&weights[j], &scale, 2);
        for (int i = 2; i < 34; i += 4) {
            const uint32_t v = rng();
            std::memcpy(&weights[j + i], &v, 4);
        }
    }
    Buffer<uint8_t> blobs(weights);
    run({1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257}, blobs.p, size, 4, reps);
    run({17}, blobs.p, size, 7, reps);
    run({65, 128, 221, 77, 104, 197, 101, 98, 57, 112, 112, 115, 300, 129, 81, 35}, blobs.p, size, 8, reps);
    run(std::vector<int>(16, 128), blobs.p, size, 9, reps);
    run({2, 3, 33, 17, 15, 17, 1025}, blobs.p, size, 11, reps);
    run({0, 128, 0, 48, 0, 63, 0}, blobs.p, size, 6, reps);
    for (int n : {24, 32, 48, 64, 80, 96, 112, 129, 160, 192, 224, 256}) run(std::vector<int>(16, n), blobs.p, size, n, reps);
}
