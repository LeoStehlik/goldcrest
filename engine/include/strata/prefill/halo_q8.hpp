#pragma once
#include "strata/kernels/iq_kernels.hpp"

namespace strata::prefill {
// Only the prompt path has a CPU routing table. The input and the intermediate
// use the native i8 expert format (32 signed codes, FP32 activation scale).
bool halo_q8_prefill(const kernels::NativeExpertLayout& layout, const uint8_t* const* blobs,
                     const int* offsets, int groups, const int* token, const void* input,
                     void* scratch, float* output, void* stream);
// One launch pair across all routed experts. Fully resident layers only.
bool halo_q8_layer(const kernels::NativeExpertLayout& layout, const uint8_t* const* blobs, const int* offsets, int groups,
                   const int* token, const void* input, void* scratch, float* output, void* stream, bool separated = false);
// Full-residency W8A16 path. Input is [32, round_up(rows,128), 64] in
// FP16. Scratch and output are [routed rows, 512/2048] in FP16. As in the
// integer path, token[] is a device array of indices into the input rows.
bool halo_q8_wide_layer(const kernels::NativeExpertLayout& layout, const uint8_t* const* blobs, const int* offsets, int groups,
                        const int* token, const void* panels, void* scratch, void* output, void* stream, int rows, bool separated = false);
}
