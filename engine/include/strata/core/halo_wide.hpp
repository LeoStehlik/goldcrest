#pragma once

#include <cstdlib>
#include <cstring>
#include "strata/core/halo_env.hpp"

namespace strata::core {
// This path is a single arithmetic profile. In particular, never combine a
// tiled producer with a reader expecting a conventional row-major array.
// The packaged Linux gfx1151 worker validates device, layout and residency.
inline bool halo_q4_wide() {
#if defined(__linux__) && defined(STRATA_HALO_Q4_BUILD) && defined(STRATA_USE_HIP)
    static const bool enabled = [] {
        const auto on = [](const char* key) { return halo_env_truthy(std::getenv(key)); };
        const auto one = [](const char* key) {
            const char* s = std::getenv(key);
            return s && !std::strcmp(s, "1");
        };
        const char* order = std::getenv("STRATA_HALO_Q4_ORDERED");
        const char* wide = std::getenv("STRATA_HALO_Q4_WIDE");
        return wide && !std::strcmp(wide, "1") && on("STRATA_HALO_Q4") && !on("STRATA_HALO_Q4_EXACT") &&
               one("STRATA_HALO_Q4_GATES") && one("STRATA_HALO_Q4_DOWN_EXACT") && on("STRATA_HALO_Q4_RESIDENT") &&
               on("STRATA_HALO_Q4_EXPERT_WMMA") && order && !std::strcmp(order, "padded");
    }();
    return enabled;
#else
    return false;
#endif
}
} // namespace strata::core
