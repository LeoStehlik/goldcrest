// CPU checks for the request-local DFlash2 width policy. The research replay
// additionally compares all decisions in the calibration and held-out traces.
#include "strata/core/flash_window.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>

using strata::core::flash::Window;

int main() {
    Window fresh;
    std::array<float, 7> p{};
    p.fill(1.0f);
    for (int cap = 1; cap <= 12; ++cap) {
        if (fresh.choose(p.data(), cap) != std::min(cap, 8)) return 1;
    }
    for (int n = 0; n < 7; ++n) {
        for (float x : {0.0f, -0.5f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
            p[n] = x;
            if (fresh.choose(p.data(), 8) != n + 1) return 2;
            p[n] = 1.0f;
        }
    }
    // Recent successes raise the cost of a speculative row, as measured
    // in the number of tokens the worker could have produced in that time.
    p[0] = 0.6f;
    Window busy;
    for (int i = 0; i < 80; ++i) busy.observe(8, 7);
    if (busy.choose(p.data(), 2) != 1 || fresh.choose(p.data(), 2) != 2) return 3;
    for (int i = 0; i < 80; ++i) busy.observe(8, 0);
    if (busy.choose(p.data(), 2) != 2) return 4;
    for (int i = 0; i < 80; ++i) {
        fresh.observe(0, 0);
        fresh.observe(9, 0);
        fresh.observe(8, 8);
        fresh.observe(7, -1);
    }
    if (fresh.choose(p.data(), 2) != 2) return 5;
    std::puts("Flash-Next window caps, invalid confidence and request histories passed");
}
