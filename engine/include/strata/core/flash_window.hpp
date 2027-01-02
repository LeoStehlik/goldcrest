#pragma once

#include <algorithm>
#include <cmath>

namespace strata::core::flash {

// One instance per request. A row is worth trying when the expected tokens
// it adds pay for the extra verification time at the recent decode rate.
// Only draft widths change. Every proposed token still visits the target.
class Window {
    // Median milliseconds per round at each width on gfx1151. See the
    // Flash-Next study for the timing sweep and held-out traces.
    static constexpr double cost[8] = {48.824, 55.501, 61.5615, 67.5745, 73.9825, 80.3725, 89.129, 96.8945};
    double earned = 16.0;
    double elapsed = 380.0;

public:
    int choose(const float* confidence, int cap) const {
        const double rate = std::clamp(earned / elapsed, 0.023, 0.072);
        double reach = 1.0, gain = 0.0, best = 0.0;
        int width = 1;
        for (int i = 1; i < std::min(cap, 8); ++i) {
            const double x = confidence[i - 1];
            if (!(x > 0.0 && x <= 1.0)) break;
            // Conditional hit rate, fitted on 36 complete training prompts
            // (34,822 labels). The first position has depth zero.
            const double logit = -0.9811 - 0.0438 * (i - 1) + 2.4719 * (x - 0.8) +
                                 4.19 * std::sqrt(1.0 - x) + 1.403 * (-std::log(1.005 - x) - 2.0);
            reach *= 1.0 / (1.0 + std::exp(-logit));
            gain += reach - rate * (cost[i] - cost[i - 1]);
            if (gain > best) {
                best = gain;
                width = i + 1;
            }
        }
        return width;
    }

    void observe(int width, int accepted) {
        if (width > 0 && width <= 8 && accepted >= 0 && accepted < width) {
            earned = 0.94 * earned + 1 + accepted;
            elapsed = 0.94 * elapsed + cost[width - 1];
        }
    }
};

} // namespace strata::core::flash
