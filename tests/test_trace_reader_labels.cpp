// tests/test_trace_reader_labels.cpp - TraceReader owns its labels (review item 6).
//
// Writes a small trace with labelled events, loads it, and checks that every label is read back
// correctly and stays valid while the reader lives. Where the C heap can be measured (Windows
// _heapwalk, glibc mallinfo2) it also checks that repeated loads don't grow the heap: before the
// fix every label was strdup'd and never freed.
#include "utils/trace_reader.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#if defined(_WIN32) || defined(__GLIBC__)
#include <malloc.h>
#endif

// Bytes currently allocated on the C heap, or -1 where we can't tell.
static long long heap_in_use() {
#if defined(_WIN32)
    _HEAPINFO hi{};
    long long bytes = 0;
    int st;
    while ((st = _heapwalk(&hi)) == _HEAPOK)
        if (hi._useflag == _USEDENTRY) bytes += static_cast<long long>(hi._size);
    return st == _HEAPEND ? bytes : -1;
#elif defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
    return static_cast<long long>(mallinfo2().uordblks);
#else
    return -1;
#endif
}

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

static void write_event(FILE* f, ggml_viz::EventType type, uint64_t ts, const char* label) {
    ggml_viz::Event e{};
    e.type = type;
    e.timestamp_ns = ts;
    e.thread_id = 7;
    fwrite(&e.type, sizeof(e.type), 1, f);
    fwrite(&e.timestamp_ns, sizeof(e.timestamp_ns), 1, f);
    fwrite(&e.thread_id, sizeof(e.thread_id), 1, f);
    fwrite(&e.data, sizeof(e.data), 1, f);
    uint8_t has_label = label ? 1 : 0;
    fwrite(&has_label, 1, 1, f);
    if (label) {
        uint32_t len = static_cast<uint32_t>(strlen(label));
        fwrite(&len, sizeof(len), 1, f);
        fwrite(label, 1, len, f);
    }
}

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "test_trace_labels.ggmlviz";
    const std::vector<const char*> labels = {"matrix_A", nullptr, "final_result", "", "x"};
    {
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) {
            std::cerr << "cannot write " << path << "\n";
            return 1;
        }
        ggml_viz::TraceReader::TraceHeader h{};
        memcpy(h.magic, "GGMLVIZ1", 8);
        h.version = 1;
        fwrite(&h, sizeof(h), 1, f);
        for (size_t i = 0; i < labels.size(); ++i)
            write_event(f, ggml_viz::EventType::OP_COMPUTE_BEGIN, 100 + i, labels[i]);
        fclose(f);
    }

    auto load_and_check = [&]() {
        ggml_viz::TraceReader reader(path);
        CHECK(reader.is_valid());
        CHECK(reader.event_count() == labels.size());
        if (reader.event_count() != labels.size()) return;
        std::vector<std::string> copies;
        for (size_t i = 0; i < labels.size(); ++i) {
            const char* got = reader.events()[i].label;
            if (!labels[i]) {
                CHECK(got == nullptr);
            } else {
                CHECK(got != nullptr && std::string(got) == labels[i]);
            }
            copies.push_back(got ? got : "<null>");
        }
        // Labels stay valid (same text) after more reads through the reader.
        (void)reader.get_op_timings();
        for (size_t i = 0; i < labels.size(); ++i) {
            const char* got = reader.events()[i].label;
            CHECK((got ? std::string(got) : std::string("<null>")) == copies[i]);
        }
    };

    load_and_check();  // first load warms up any one-time allocations
    const int rounds = 200;
    const long long before = heap_in_use();
    for (int i = 0; i < rounds && failures == 0; ++i) load_and_check();
    const long long after = heap_in_use();
    if (before >= 0 && after >= 0) {
        // 4 labels (25 bytes with NULs) per load leaked 5000 bytes over 200 loads before the fix.
        std::cout << "heap growth over " << rounds << " loads: " << (after - before) << " bytes\n";
        if (after - before > 1024) {
            std::cerr << "FAIL: heap grew by " << (after - before) << " bytes; labels are leaking\n";
            ++failures;
        }
    } else {
        std::cout << "heap check: skipped (heap not measurable on this platform)\n";
    }
    remove(path.c_str());
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "trace_reader labels: all checks passed\n";
    return 0;
}
