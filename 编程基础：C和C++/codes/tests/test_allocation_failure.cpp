#include <cstdlib>
#include <iostream>
#include <new>

#include "check.hpp"
#include "interview/lru_cache.hpp"

namespace {
// This executable is single-threaded; fail only the selected allocation.
long remaining = -1;
}  // namespace

void* operator new(std::size_t size) {
    if (remaining == 0) {
        remaining = -1;
        throw std::bad_alloc();
    }
    if (remaining > 0) {
        --remaining;
    }
    if (void* memory = std::malloc(size == 0 ? 1 : size)) {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

int main() {
    for (long fail_at = 0; fail_at < 2; ++fail_at) {
        interview::LruCache cache(2);
        CHECK(cache.put(1, 10) && cache.put(2, 20));
        remaining = fail_at;
        bool failed = false;
        try {
            cache.put(3, 30);
        } catch (const std::bad_alloc&) {
            failed = true;
        }
        remaining = -1;
        CHECK(failed && cache.valid() && cache.size() == 2);
        CHECK(cache.get(3) == nullptr);
        CHECK(cache.get(1) && cache.get(2));
    }
    interview::LruCache cache(2);
    CHECK(cache.put(1, 1) && cache.put(2, 2));
    remaining = 0;
    const int* value = cache.get(1);
    const bool updated = cache.put(1, 7);
    const long untouched = remaining;
    remaining = -1;
    CHECK(value && *value == 7 && updated && untouched == 0 && cache.valid());
    std::cout << "list/index allocation rollback and allocation-free hits passed\n";
}
