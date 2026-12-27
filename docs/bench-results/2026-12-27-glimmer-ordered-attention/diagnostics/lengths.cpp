// Isolated gfx1151 sweep. Run with the staged (dual KV format) Glimmer library.
// Compare the ordered result with the original unsplit calculation before timing.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "hip/layers.hpp"
#include "hip/packed_gemv.hpp"

namespace {
using namespace gufo::models::muse_glimmer::rocm;

void check(hipError_t err) {
  if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}
template <typename T>
struct Device {
  T* p{};
  explicit Device(std::size_t n) {
    check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { (void)hipFree(p); }
  void write(std::vector<T> data) {
    check(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  auto read(std::size_t n) const {
    std::vector<T> data(n);
    check(hipMemcpy(data.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return data;
  }
};
struct Event {
  hipEvent_t ev{};
  Event() { check(hipEventCreate(&ev)); }
  ~Event() { (void)hipEventDestroy(ev); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};
struct Case {
  unsigned rows, first, window, tiles;
};
constexpr unsigned heads = 2, max_rows = 2048, depth = 131072;
constexpr KeySegments segment{256, 256, 0};
constexpr std::size_t width = heads * kShare * kHeadDim;

void bench(const AttentionArgs& a) {
  Event start, stop;
  constexpr int pairs = 12;
  for (int n = 0; n < pairs; ++n) {
    for (int j = 0; j < 2; ++j) {
      bool ref = (n + j) % 2 == 0;
      check(hipEventRecord(start.ev, nullptr));
      (ref ? Attention : WholeAttention)(a, nullptr);
      check(hipEventRecord(stop.ev, nullptr));
      check(hipEventSynchronize(stop.ev));
      float ms = 0;
      check(hipEventElapsedTime(&ms, start.ev, stop.ev));
      std::printf("%s %u %u %u %u %d %.6f\n", ref ? "auto" : "whole", a.first_position,
                  a.window, a.rows, unsigned(a.cache.packed), n, ms);
    }
  }
}

int run() {
  constexpr std::size_t size = depth * heads * kHeadDim;
  constexpr unsigned full = depth / kKeyTile;
  Device<std::uint16_t> q(max_rows * width), k(size), v(size);
  Device<float> gate(max_rows * width), out(max_rows * width);
  const auto partials = AttentionPartialFloats(heads, depth, segment);
  Device<float> scratch(partials + 16);
  std::mt19937 rng(375);
  auto sample = [&](float mag) {
    return (static_cast<int>(rng() % 65535) - 32767) * mag / 32767;
  };
  auto half = [&](std::size_t count, float mag) {
    std::vector<std::uint16_t> data(count);
    for (auto& d : data) d = std::bit_cast<std::uint16_t>(static_cast<_Float16>(sample(mag)));
    return data;
  };
  auto g = std::vector<float>(max_rows * width);
  for (auto& d : g) d = sample(2.4f);
  gate.write(std::move(g));
  // The FP16 test data also supplies arbitrary 4-bit patterns. Give
  // every 32-value group its own finite packed scale and offset.
  Device<std::uint32_t> km(size / kKvGroup), vm(size / kKvGroup);
  auto meta = [&](float scale) {
    std::vector<std::uint32_t> words(size / kKvGroup);
    for (auto& w : words) {
      auto bits = [](float x) {
        return std::bit_cast<std::uint16_t>(static_cast<_Float16>(x));
      };
      w = bits(scale + sample(scale * .25f)) |
          (std::uint32_t{bits(-8.0f + sample(.5f))} << 16);
    }
    return words;
  };
  km.write(meta(.03f));
  vm.write(meta(.3f));
  auto compare = [&](Case c, bool packed = false) {
    const std::size_t n = c.rows * width;
    AttentionArgs a{q.p,
                    gate.p,
                    {k.p, v.p, c.tiles},
                    out.p,
                    scratch.p,
                    c.rows,
                    heads,
                    c.first,
                    c.window,
                    c.window ? kSlidingSegments : kGlobalSegments};
    if (packed) {
      a.cache.packed = true;
      a.cache.k_meta = km.p;
      a.cache.v_meta = vm.p;
    }
    a.partial_floats = partials;
    // The fallback with no workspace runs the unsplit kernel for the same rows.
    auto oracle = a;
    oracle.partial_floats = 0;
    WholeAttention(oracle, nullptr);
    auto expected = out.read(n);
    check(hipMemset(out.p, 0x55, n * sizeof(float)));
    WholeAttention(a, nullptr);
    auto result = out.read(n);
    for (std::size_t i = 0; i < n; ++i)
      if (!std::isfinite(expected[i]) || std::memcmp(&expected[i], &result[i], sizeof(float)))
        throw std::runtime_error("ordered answer differs from whole baseline");
    bench(a);
  };
  k.write(half(size, .24f));
  v.write(half(size, 2.4f));
  q.write(half(max_rows * width, 1.8f));
  for (auto rows :
       {1u, 8u, 16u, 17u, 18u, 20u, 24u, 25u, 31u, 32u, 33u, 40u, 48u, 56u, 64u}) {
    for (auto start : {128u, 768u, 2048u, 8192u, 32768u, 100088u, 100858u}) {
      compare({rows, start, 0, full}, true);
      compare({rows, start, 2048, 274});
    }
  }
  return 0;
}
}  // namespace
int main() { return run(); }
