// Single-worker, two-pass Flash-Next on gfx1151. The host enables this only
// after checking the serve options. Device kernels are selected at capture.
#pragma once

#if defined(GOLDCREST_FLASH_T2_BUILD)
namespace strata::core::flash {

inline bool enabled = false;

// Short prompts use the original eight-row BLAS graph. For verification,
// width eight must accumulate in the same order as widths one through seven.
enum class Phase { normal, read, decode };
inline thread_local Phase phase = Phase::normal;
struct Scope {
    Phase saved = phase;
    explicit Scope(Phase next) { phase = next; }
    ~Scope() { phase = saved; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

inline bool aligned() { return enabled && phase == Phase::decode; }

inline constexpr int vocabulary = 248320;
inline constexpr int rank = 256;
inline constexpr int blocks = 2560 / 32;
inline constexpr int candidates = 4;
inline constexpr int entries = candidates * (vocabulary / 256);
static_assert(vocabulary % 256 == 0 && entries == 3880);

} // namespace strata::core::flash
#endif
