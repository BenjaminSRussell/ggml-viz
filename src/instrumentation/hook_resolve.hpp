// src/instrumentation/hook_resolve.hpp
// Pure helpers for deciding whether a symbol resolved with dlsym() can be
// used as the "original" implementation behind one of our interposed ggml
// functions. Kept free of dlfcn/ggml headers so it can be unit-tested on
// any platform.
#pragma once

#include <initializer_list>

namespace ggml_viz {
namespace hook_resolve {

// A resolved pointer is usable as the original only if it is non-null and is
// not our own override. Under LD_PRELOAD a global lookup (dlopen(NULL) +
// dlsym) can return the preloaded override itself; calling that as the
// "original" would recurse, and treating it as "found" would hide the miss.
// `self` is the address of our override, or nullptr when no override is
// compiled in (test builds).
inline bool is_usable_original(const void* resolved, const void* self) {
    return resolved != nullptr && resolved != self;
}

// Return the first usable candidate, in priority order (for example
// dlsym(RTLD_NEXT, name) first, then a global lookup), or nullptr if none is.
inline const void* pick_original(std::initializer_list<const void*> candidates,
                                 const void* self) {
    for (const void* candidate : candidates) {
        if (is_usable_original(candidate, self)) {
            return candidate;
        }
    }
    return nullptr;
}

} // namespace hook_resolve
} // namespace ggml_viz
