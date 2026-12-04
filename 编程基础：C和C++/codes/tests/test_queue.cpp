#include <atomic>
#include <future>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#include "check.hpp"
#include "interview/bounded_queue.hpp"

int main() {
    bool rejected_zero = false;
    try {
        interview::BoundedQueue<int> invalid(0);
    } catch (const std::invalid_argument&) {
        rejected_zero = true;
    }
    CHECK(rejected_zero);
    for (const std::size_t capacity : {1U, 7U, 64U}) {
        constexpr int producers = 4;
        constexpr int per_producer = 5000;
        interview::BoundedQueue<int> queue(capacity);
        std::vector<std::atomic<int>> seen(producers * per_producer);
        for (auto& value : seen) {
            value.store(0, std::memory_order_relaxed);
        }
        std::atomic<bool> valid{true};
        std::vector<std::thread> readers;
        for (int i = 0; i < 3; ++i) {
            readers.emplace_back([&] {
                while (auto value = queue.pop()) {
                    if (*value < 0 || *value >= producers * per_producer) {
                        valid.store(false);
                    } else {
                        seen[static_cast<std::size_t>(*value)].fetch_add(1);
                    }
                }
            });
        }
        std::vector<std::thread> writers;
        for (int p = 0; p < producers; ++p) {
            writers.emplace_back([&, p] {
                for (int i = 0; i < per_producer; ++i) {
                    if (!queue.push(p * per_producer + i)) {
                        valid.store(false);
                    }
                }
            });
        }
        for (auto& writer : writers) {
            writer.join();
        }
        queue.close();
        queue.close();
        for (auto& reader : readers) {
            reader.join();
        }
        CHECK(valid.load());
        for (const auto& value : seen) {
            CHECK(value.load() == 1);
        }
        CHECK(!queue.push(1));
        CHECK(!queue.pop());
    }

    // Deterministic drain and FIFO checks independent of concurrent scheduling.
    interview::BoundedQueue<int> draining(3);
    CHECK(draining.push(1) && draining.push(2) && draining.push(3));
    draining.close();
    for (int i = 1; i <= 3; ++i) {
        CHECK(draining.pop() == i);
    }
    CHECK(!draining.pop());

    // close() must release both an empty reader and a full-queue producer.
    interview::BoundedQueue<int> empty(1);
    auto reader = std::async(std::launch::async, [&] { return empty.pop(); });
    empty.close();
    CHECK(!reader.get());
    interview::BoundedQueue<int> full(1);
    CHECK(full.push(7));
    auto writer = std::async(std::launch::async, [&] { return full.push(8); });
    full.close();
    CHECK(!writer.get());
    CHECK(full.pop() == 7 && !full.pop());

    interview::BoundedQueue<std::unique_ptr<int>> owning(1);
    CHECK(owning.push(std::make_unique<int>(42)));
    owning.close();
    const auto value = owning.pop();
    CHECK(value && **value == 42);
    std::cout << "60000 MPMC items delivered exactly once; drain, close and move-only passed\n";
}
