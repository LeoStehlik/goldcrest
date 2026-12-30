#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::prefill {
// At most two periodic boundaries plus a near-tail boundary inside 32K.
// Rows are relative to the batch. Zero is the unused sentinel.
struct HaloGdnMarks {
    int rows[3];
    float* dest[3];
};
struct HaloMarks {
    HaloGdnMarks gdn{};
    int n = 0, gdns = 0, indexers = 0;
    uint8_t* ple[3]{};
    uint8_t* tail[3]{};
    uint8_t* dead[3]{};
    uint8_t* pos[3]{};
    size_t tail_size = 0, dead_size = 0;
    int64_t first = -1;
    unsigned histories = 0;
    bool complete = false;
};
} // namespace strata::prefill
