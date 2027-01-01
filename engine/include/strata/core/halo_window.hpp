#pragma once

#include "strata/core/halo_q4.hpp"
#include <algorithm>
#include <cmath>
#include "strata/core/halo_economic.hpp"
#include <cstdlib>
#include <cstdint>

namespace strata::core {

// One controller per request. Decide a prefix of the draft tree from its
// reach probabilities and the recent rate of accepted tokens. The sampling
// path and the target model never consult these estimates.
struct HaloWindow {
    bool enabled = false;
    double earned = 7.0;
    double elapsed = 88.0;

    static double cost(int width) {
        // Approximate milliseconds for DFlash2 and Q8_0 verification on
        // gfx1151. Fixed costs keep the choice independent of host timing.
        constexpr double msec[9] = {0, 21.8, 25.6, 28.5, 31.0, 33.1, 35.9, 37.5, 40.8};
        // A fixed time table keeps choices independent of pauses in the host.
        // Cell 0 is unused. Short runs include the draft and the verifier.
        constexpr double short_cost[9] = {0, 19.94, 21.93, 24.55, 26.91, 29.13, 31.32, 33.18, 35.78};
        return halo_q4_sustained() ? short_cost[width] : msec[width];
    }

    void observe(int width, int accepted) {
        if (width < 1 || width > 8 || accepted < 0 || accepted >= width) return;
        earned = earned * 0.94 + (1 + accepted);
        elapsed = elapsed * 0.94 + cost(width);
    }

    int choose(const float* confidence, int limit, const int32_t* parent, const int32_t* tok = nullptr) const {
        const double rate = std::clamp(earned / elapsed, 0.048, 0.157);
        if (parent && tok && limit == 8 && halo_q4_sustained()) {
            double charge[8];
            for (int i=0; i<8; ++i) charge[i]=cost(i+1);
            const int n = halo_economic_width(confidence, parent, tok, rate, 1, charge);
            if (n) return n;
        }
        double survival = 1.0, best = 0.0, gain = 0.0;
        int n = 1;
        int depth[8] = {};
        for (int t = 2; t <= std::min(limit, 8); ++t) {
            const double q = std::clamp((double) confidence[t - 2], 0.0, 1.0);
            if (parent) {
                // Reach already includes the probability of the parent.
                // Longer paths are more likely to overestimate acceptance.
                const int p = parent[t - 1];
                if (p < 0 || p >= t - 1) break;
                depth[t - 1] = depth[p] + 1;
                gain += std::pow(q, 1.0 + 0.1 * depth[p]);
            } else {
                // Linear proposals give a conditional probability per row.
                survival *= q;
                gain += survival;
            }
            // The first row is necessary. Charge the extra rows for the
            // progress the next step could make in the same time.
            const double value = gain - rate * (cost(t) - cost(1));
            if (value > best) { best = value; n = t; }
        }
        return n;
    }
};

}  // namespace strata::core
