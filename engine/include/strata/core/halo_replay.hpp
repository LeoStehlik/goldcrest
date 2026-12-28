#pragma once

// Host-side dispatch only. The serial Q4 reader scopes this to one physical
// prefill part. No other request or decode path inherits the narrower gates.
namespace strata::halo_replay {
inline thread_local bool narrow = false;
inline thread_local bool keep = false;
struct Scope {
    bool old_narrow = narrow, old_keep = keep;
    Scope(bool enabled, bool suffix) {
        keep = enabled;
        narrow = enabled && suffix;
    }
    Scope(const Scope&) = delete;
    ~Scope() { narrow = old_narrow; keep = old_keep; }
};
}
