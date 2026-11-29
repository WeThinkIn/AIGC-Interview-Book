#include <array>
#include <cstddef>
#include <iostream>
#include <memory_resource>
#include <vector>

#include "check.hpp"

class CountingResource : public std::pmr::memory_resource {
public:
    std::size_t allocations = 0;

private:
    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        ++allocations;
        return std::pmr::new_delete_resource()->allocate(bytes, alignment);
    }
    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
    }
    bool do_is_equal(const memory_resource& other) const noexcept override {
        return this == &other;
    }
};

int main() {
    alignas(std::max_align_t) std::array<std::byte, 8192> storage{};
    CountingResource upstream;
    std::pmr::monotonic_buffer_resource arena(storage.data(), storage.size(), &upstream);
    {
        std::pmr::vector<int> values(&arena);
        values.reserve(1000);
        for (int i = 0; i < 1000; ++i) {
            values.push_back(i);
        }
        CHECK(values[999] == 999);
        CHECK(upstream.allocations == 0);
    }
    arena.release();
    std::cout << "arena objects destroyed before release; no upstream allocation\n";
}
