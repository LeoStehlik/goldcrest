#pragma once
#include "strata/kernels/iq_kernels.hpp"

namespace strata::prefill {
// Only the prompt path has a CPU routing table. The input and the intermediate
// use the native i8 expert format (32 signed codes, FP32 activation scale).
bool halo_q8_prefill(const kernels::NativeExpertLayout& layout, const uint8_t* const* blobs,
                     const int* offsets, int groups, const int* token, const void* input,
                     void* scratch, float* output, void* stream);
}
