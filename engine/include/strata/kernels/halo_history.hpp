#pragma once
#include "strata/core/halo_q4.hpp"
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

// Storage is session-owned, with the same lifetime as the recurrent state.
// Bound the history to seven retained corrections plus eight new ones.
struct alignas(64) HaloHistory {
    int count;
    float decay[15];
    float key[15][128];
    float change[15][128];
};

inline int halo_history_limit() {
    return ::strata::core::halo_q4_sustained() ? 8 : 0;
}

void halo_history_finish(float* bank, int64_t stride, void* records, int layers, void* stream);
void halo_history_verify(float* bank, const float* h, const float* gate, const float* beta,
                         float* y, int T, float* saved, const float* z, const float* gamma, float eps,
                         void* xq, const int32_t* plan, void* records, void* stream);
void halo_combined_verify(float* bank, float* h, const float* gate, const float* beta,
                          float* y, int T, float* saved, const float* z, const float* gamma, float eps,
                          void* xq, const int32_t* plan, void* records, void* stream,
                          const float* conv, const float* qkv, const float* weights, const int32_t* parents);
void halo_history_accept(float* bank, int64_t stride, const float* qkv, const float* h,
                         const float* gate, const float* saved, int max_t, const int32_t* path,
                         bool tree, void* records, void* stream);

} // namespace strata::kernels
