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
    Buffer<uint8_t> xq(size_t(rows) * H / 32 * 36),
        old(groups > 16 ? hsize : k::native_expert_i8_scratch_bytes(rows, groups, F)), scratch(hsize + 64);
    GPU(hipMemset(got.p, 0x55, (size_t(rows) * H + 64) * 4));
    GPU(hipMemset(scratch.p, 0x55, hsize + 64));
    GPU(hipMemset(ref.p, 0x55, (size_t(rows) * H + 64) * 4));
    k::native_expert_i8_quantize(input.p, rows, H, xq.p, nullptr);
    auto call = [&](bool wave) {
        if (groups > 16) {
            if (wave) {
                REQUIRE(strata::prefill::halo_q8_layer(layout, host_ptr.data(), offsets.data(), groups, ti.p, xq.p, scratch.p,
                                                       got.p, nullptr));
            } else {
                // Use the independently verified group path with local row indices.
                for (int first = 0; first < groups; first += 16) {
                    const int base = offsets[first], n = std::min(groups - first, 16);
                    int rel[17];
                    for (int j = 0; j <= n; ++j)
                        rel[j] = offsets[first + j] - base;
                    if (!rel[n]) continue;
                    REQUIRE(strata::prefill::halo_q8_prefill(layout, host_ptr.data() + first, rel, n, ti.p + base, xq.p,
                                                             old.p + size_t(base) * F / 32 * 36, ref.p + size_t(base) * H,
                                                             nullptr));
                }
            }
            return;
        }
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
        auto resident = [&](const int* ends, int ne) {
            return strata::prefill::halo_q8_layer(layout, host_ptr.data(), ends, ne, ti.p, xq.p, scratch.p, got.p, nullptr);
        };
        REQUIRE(!resident(offsets.data(), 257));
        REQUIRE(!resident(backwards.data(), groups));
        backwards.back() = 65537;
        REQUIRE(!resident(backwards.data(), groups));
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
// Reference with a sparse, deterministic Q8_0 backbone. Every output has a
// single nonzero term in each product. Rotate the chosen input by expert so
// that repeating the last live row, a wrong tile offset, or a stale panel
// cannot silently pass. Check both half outputs, including the padded tail.
void test_wide() {
    constexpr int n = 4089, pitch = 4096;
    const auto layout = k::native_expert_layout(8, 8, H, F);
    const std::vector<int> counts = {1, 63, 64, 127, 128, 129, 255, 256, 257, 513};
    std::vector<int> bounds(1, 0);
    for (int c : counts)
        bounds.push_back(bounds.back() + c);
    const int groups = int(counts.size()), rows = bounds.back();
    std::vector<uint8_t> weights(groups * layout.bytes);
    std::vector<_Float16> panels(size_t(pitch) * H, -19);
    std::vector<int> tokens(rows);
    for (int t = 0; t < n; ++t) {
        for (int d = 0; d < H; ++d)
            panels[((d / 64) * pitch + t) * 64 + d % 64] = _Float16((t * 13 + d * 17 + d / 64 * 3) % 31 - 15);
    }
    for (int i = 0; i < rows; ++i)
        tokens[i] = (i == 0 ? n - 1 : (i * 1217) % n);
    for (int g = 0; g < groups; ++g) {
        auto set = [&](size_t row, int d, int v) {
            uint8_t* block = weights.data() + g * layout.bytes + row + 34 * (d / 32);
            const uint16_t scale = 0x3c00; // 1 in FP16
            std::memcpy(block, &scale, sizeof(scale));
            block[2 + d % 32] = uint8_t(v);
        };
        // +/-16 places nonzero gates well outside an FP16 rounding
        // boundary and makes the expected SiLU stable across libm versions.
        for (int d = 0; d < F; ++d) {
            set(size_t(d) * layout.gu_row, (d * 5 + g * 111) % H, 16);
            set(layout.up_off + size_t(d) * layout.gu_row, (d * 11 + g * 9) % H, -1);
        }
        for (int d = 0; d < H; ++d)
            set(layout.down_off + size_t(d) * layout.d_row, (d * 3 + g) % F, (d & 1) ? 2 : -1);
    }
    Buffer<uint8_t> device_weights(weights);
    std::vector<const uint8_t*> blobs;
    for (int g = 0; g < groups; ++g)
        blobs.push_back(device_weights.p + g * layout.bytes);
    Buffer<_Float16> x(panels), mid(rows * F + 16), out(rows * H + 16);
    Buffer<int> ids(tokens);
    GPU(hipMemset(mid.p, 0xa5, (rows * F + 16) * 2));
    GPU(hipMemset(out.p, 0xa5, (rows * H + 16) * 2));
    auto call = [&](const int* offsets, int s, const void* input) {
        return strata::prefill::halo_q8_wide_layer(layout, blobs.data(), offsets, groups, ids.p, input, mid.p, out.p, nullptr,
                                                   s);
    };
    REQUIRE(!call(bounds.data(), 4088, x.p));
    REQUIRE(!call(bounds.data(), 32769, x.p));
    REQUIRE(!call(bounds.data(), n, nullptr));
    auto invalid = bounds;
    invalid[3] = 0;
    REQUIRE(!call(invalid.data(), n, x.p));
    invalid = bounds;
    invalid.back() = n * 8 + 1;
    REQUIRE(!call(invalid.data(), n, x.p));
    REQUIRE(call(bounds.data(), n, x.p));
    std::vector<_Float16> actual_mid(rows * F + 16), actual_out(rows * H + 16);
    GPU(hipMemcpy(actual_mid.data(), mid.p, actual_mid.size() * 2, hipMemcpyDeviceToHost));
    GPU(hipMemcpy(actual_out.data(), out.p, actual_out.size() * 2, hipMemcpyDeviceToHost));
    for (int g = 0; g < groups; ++g) {
        for (int i = bounds[g]; i < bounds[g + 1]; ++i) {
            auto at = [&](int d) { return double(panels[((d / 64) * pitch + tokens[i]) * 64 + d % 64]); };
            for (int d = 0; d < F; ++d) {
                const double gate = 16.0 * at((d * 5 + g * 111) % H);
                const double up = -at((d * 11 + g * 9) % H);
                const _Float16 expected = _Float16(gate / (1.0 + std::exp(-gate)) * up);
                REQUIRE(actual_mid[i * F + d] == expected);
            }
            for (int d = 0; d < H; ++d) {
                const float v = actual_mid[i * F + (d * 3 + g) % F];
                REQUIRE(actual_out[i * H + d] == _Float16(v * ((d & 1) ? 2 : -1)));
            }
        }
    }
    std::array<unsigned char, 32> canary;
    canary.fill(0xa5);
    REQUIRE(!std::memcmp(actual_mid.data() + rows * F, canary.data(), canary.size()));
    REQUIRE(!std::memcmp(actual_out.data() + rows * H, canary.data(), canary.size()));
    std::printf("Q8_0 wide routing and FP16 panels: %d rows, %d mid and %d output values matched\n", rows, rows * F, rows * H);
}
} // namespace
int main(int argc, char** argv) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0) return 77;
    test_wide();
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
    run(std::vector<int>(17, 127), blobs.p, size, 123, reps);
    run(std::vector<int>(255, 128), blobs.p, size, 124, reps);
    run(std::vector<int>(256, 256), blobs.p, size, 125, reps);
    std::vector<int> ragged(256, 129);
    for (int i = 0; i < 256; i += 4) {
        ragged[i] = 0;
        ragged[i + 1] = 1;
        ragged[i + 2] = 257;
    }
    run(ragged, blobs.p, size, 126, reps);
    std::vector<int> crowded(256, 129);
    crowded.back() = 65536 - 255 * 129;
    run(crowded, blobs.p, size, 127, reps);
}
