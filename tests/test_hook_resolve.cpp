// tests/test_hook_resolve.cpp
// Unit tests for the "is this resolved original usable" decision used by the
// LD_PRELOAD hooks (src/instrumentation/hook_resolve.hpp). Under LD_PRELOAD,
// a global dlsym lookup can return our own override; that must never be
// accepted as the original.

#include "hook_resolve.hpp"
#include <cstdio>

using ggml_viz::hook_resolve::is_usable_original;
using ggml_viz::hook_resolve::pick_original;

static int failures = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                \
        }                                                              \
    } while (0)

int main() {
    int self_obj = 0, real_obj = 0, other_obj = 0;
    const void* self = &self_obj;
    const void* real = &real_obj;
    const void* other = &other_obj;

    // is_usable_original
    CHECK(!is_usable_original(nullptr, self));
    CHECK(!is_usable_original(self, self));      // self-resolution is rejected
    CHECK(is_usable_original(real, self));
    CHECK(!is_usable_original(nullptr, nullptr)); // test build: no override
    CHECK(is_usable_original(real, nullptr));

    // pick_original: RTLD_NEXT result preferred when usable
    CHECK(pick_original({real, other}, self) == real);
    // RTLD_NEXT missing: fall back to global lookup
    CHECK(pick_original({nullptr, real}, self) == real);
    // The LD_PRELOAD bug: global lookup returns our own override -> unresolved
    CHECK(pick_original({nullptr, self}, self) == nullptr);
    // Self first, real second: skip self
    CHECK(pick_original({self, real}, self) == real);
    // Nothing found
    CHECK(pick_original({nullptr, nullptr}, self) == nullptr);
    CHECK(pick_original({}, self) == nullptr);

    if (failures) {
        std::fprintf(stderr, "test_hook_resolve: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_hook_resolve: all checks passed\n");
    return 0;
}
