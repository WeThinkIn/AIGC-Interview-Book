#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <list>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "check.hpp"
#include "interview/byte_ops.h"
#include "interview/lru_cache.hpp"

namespace {
using Clock = std::chrono::steady_clock;
volatile std::uint64_t sink = 0;

// A fair semantic baseline: same key/value, recency and pre-reserved index,
// but every hit erases and re-creates the recency node.
class RebuildLru {
public:
    explicit RebuildLru(std::size_t capacity) : capacity_(capacity) {
        index_.reserve(capacity + 1);
    }
    const int* get(int key) {
        auto found = index_.find(key);
        if (found == index_.end()) {
            return nullptr;
        }
        entries_.push_front(*found->second);
        entries_.erase(found->second);
        found->second = entries_.begin();
        return &found->second->second;
    }
    bool put(int key, int value) {
        if (capacity_ == 0) {
            return false;
        }
        const auto found = index_.find(key);
        if (found != index_.end()) {
            found->second->second = value;
            get(key);
            return true;
        }
        entries_.emplace_front(key, value);
        try {
            index_.emplace(key, entries_.begin());
        } catch (...) {
            entries_.pop_front();
            throw;
        }
        if (entries_.size() > capacity_) {
            index_.erase(entries_.back().first);
            entries_.pop_back();
        }
        return true;
    }

private:
    using Entries = std::list<std::pair<int, int>>;
    std::size_t capacity_;
    Entries entries_;
    std::unordered_map<int, Entries::iterator> index_;
};

void report(const char* name, const char* variant, std::size_t size, int round, double elapsed,
            std::size_t operations, std::uint64_t checksum) {
    sink = checksum;
    std::cout << "{\"benchmark\":\"" << name << "\",\"variant\":\"" << variant
              << "\",\"size\":" << size << ",\"round\":" << round
              << ",\"ns_per_op\":" << elapsed / static_cast<double>(operations)
              << ",\"checksum\":" << checksum << "}\n";
}

struct Operation {
    int key;
    bool write;
};

template <class Cache>
std::uint64_t run_lru(const std::vector<Operation>& operations, std::size_t capacity,
                      const char* workload, const char* variant, int round) {
    Cache cache(capacity);
    for (std::size_t i = 0; i < capacity; ++i) {
        cache.put(static_cast<int>(i), static_cast<int>(i));
    }
    std::uint64_t checksum = 0;
    const auto start = Clock::now();
    for (const auto& operation : operations) {
        if (operation.write) {
            cache.put(operation.key, operation.key);
        } else if (const int* value = cache.get(operation.key)) {
            checksum += static_cast<unsigned>(*value) + 1U;
        }
    }
    const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    report(workload, variant, capacity, round, elapsed, operations.size(), checksum);
    return checksum;
}

using Copy = void* (*)(void*, const void*, std::size_t);
// A volatile function pointer preserves a real libc call in the measured loop.
Copy volatile libc_copy = &std::memcpy;

void run_copy(std::size_t size, bool standard, int round) {
    std::vector<unsigned char> source(size, 0x5A), destination(size, 0);
    const std::size_t iterations = std::max<std::size_t>(1000, 16000000 / size);
    std::uint64_t checksum = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        source[i % size] = static_cast<unsigned char>(i);
        if (standard) {
            libc_copy(destination.data(), source.data(), size);
        } else {
            CHECK(copy_bytes_checked(destination.data(), size, source.data(), size));
        }
        checksum += destination[i % size];
    }
    const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    CHECK(source == destination);
    report("copy_hot_buffer", standard ? "libc_memcpy" : "checked_loop", size, round, elapsed,
           iterations, checksum);
}

void run_vector(std::size_t size, bool reserve, int round) {
    constexpr std::size_t repetitions = 30;
    std::uint64_t checksum = 0;
    std::size_t reallocations = 0;
    const auto start = Clock::now();
    for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
        std::vector<int> values;
        if (reserve) {
            values.reserve(size);
            ++reallocations;
        }
        std::size_t old_capacity = values.capacity();
        for (std::size_t i = 0; i < size; ++i) {
            values.push_back(static_cast<int>(i));
            if (values.capacity() != old_capacity) {
                ++reallocations;
                old_capacity = values.capacity();
            }
        }
        // Every element is consumed; no dead-store-only benchmark.
        for (const int value : values) {
            checksum += static_cast<unsigned>(value);
        }
    }
    const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    report("vector_build_and_scan", reserve ? "reserve" : "growth", size, round, elapsed,
           repetitions, checksum);
    std::cout << "{\"benchmark\":\"vector_allocations\",\"variant\":\""
              << (reserve ? "reserve" : "growth") << "\",\"size\":" << size
              << ",\"round\":" << round
              << ",\"allocations_per_build\":" << static_cast<double>(reallocations) / repetitions
              << "}\n";
}
}  // namespace

int main() {
    std::mt19937 random(20261128);
    for (const std::size_t capacity : {64U, 4096U}) {
        for (const bool mixed : {false, true}) {
            std::vector<Operation> operations;
            operations.reserve(300000);
            for (std::size_t i = 0; i < 300000; ++i) {
                const auto key_range = capacity * (mixed ? 2U : 1U);
                operations.push_back(
                    {static_cast<int>(random() % key_range), mixed && random() % 10 < 3});
            }
            const char* workload = mixed ? "lru_mixed" : "lru_hits";
            for (int round = -1; round < 7; ++round) {
                std::uint64_t a = 0, b = 0;
                if (round % 2 == 0) {
                    a = run_lru<interview::LruCache>(operations, capacity, workload, "splice",
                                                     round);
                    b = run_lru<RebuildLru>(operations, capacity, workload, "rebuild", round);
                } else {
                    b = run_lru<RebuildLru>(operations, capacity, workload, "rebuild", round);
                    a = run_lru<interview::LruCache>(operations, capacity, workload, "splice",
                                                     round);
                }
                CHECK(a == b);
            }
        }
    }
    for (const std::size_t size : {32U, 1024U, 65536U}) {
        for (int round = -1; round < 7; ++round) {
            run_copy(size, round % 2 == 0, round);
            run_copy(size, round % 2 != 0, round);
        }
    }
    for (int round = -1; round < 7; ++round) {
        run_vector(100000, round % 2 == 0, round);
        run_vector(100000, round % 2 != 0, round);
    }
    return sink == 0 ? 1 : 0;
}
