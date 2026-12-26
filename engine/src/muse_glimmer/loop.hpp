#pragma once

// Experimental text-only Basalt v3 sidecar for the pinned 52-layer Meta INT4 model.
// The base owns one copy of each physical layer. The executor has one KV view per visit.
#include <hip/hip_runtime_api.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace gufo::models::muse_glimmer::rocm {
class DeviceModel;
namespace loop {

constexpr int H = 6656, Q = 4096, KV = 256, FF = 19968;
constexpr unsigned anchor = 18, start = 34, depth = 16, end = start + depth, visits = 52 + depth;
constexpr std::size_t elements = 32077312;
constexpr std::size_t scratch_width = 2 * H + FF + H + 32;
constexpr bool second(unsigned index) { return index >= start && index < end; }
constexpr unsigned last_visit(unsigned physical) {
    return physical < anchor ? physical : physical + depth;
}
static_assert(last_visit(1) == 1 && last_visit(13) == 13 && last_visit(25) == 41 &&
              last_visit(37) == 53 && last_visit(49) == 65);
constexpr bool mixing(unsigned slot) { return slot < depth && slot % 4 == 1; }

enum Target { query, key, value, output, gate, up, down, count };

struct Weights {
    const float *a{}, *b{}, *pass{}, *rem{};
    int input{}, output{};
};
struct Gate {
    const float *base{}, *pass{}, *rem{};
};
struct Transition {
    const float *norm{}, *anchor_norm{}, *a{}, *b{};
    Gate residual, delta;
};
struct Work {
    float *saved, *prev, *input, *delta, *rank;
    Work(float *ptr, std::size_t rows) : saved(ptr), prev(saved + rows * H),
        input(prev + rows * H), delta(input + rows * FF), rank(delta + rows * H) {}
};

struct Image {
    std::vector<float> data;
    std::string digest;
};
struct Adapter {
    Adapter() = default;
    Adapter(const Adapter &) = delete;
    Adapter &operator=(const Adapter &) = delete;
    ~Adapter();
    float *storage{};
    Transition entry;
    std::array<Transition, depth> mixers{};
    std::array<std::array<Weights, count>, depth> lora{};
};

// Read and validate all metadata and weights on the CPU, also used by --inspect.
Image Read(const std::filesystem::path &path);
std::shared_ptr<const Adapter> Upload(const Image &image);
void Install(DeviceModel &model, const Image &image);

// All inputs and deltas are FP32. Kernels share the executor stream.
void Enter(const Transition &t, Work work, float *x, unsigned rows, hipStream_t stream);
void Normalize(const float *x, const float *gain, float eps, float *out, unsigned rows,
               hipStream_t stream);
void SwiGLU(const float *gate, const float *up, float *out, unsigned rows, hipStream_t stream);
void Project(const Weights &w, const float *x, float *out, float *rank, unsigned rows,
             hipStream_t stream);
} // namespace loop
} // namespace gufo::models::muse_glimmer::rocm
