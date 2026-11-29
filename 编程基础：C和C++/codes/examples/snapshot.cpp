#include <atomic>
#include <iostream>
#include <memory>
#include <thread>

#include "check.hpp"

struct ModelSnapshot {
    int generation;
};

int main() {
    std::shared_ptr<const ModelSnapshot> active = std::make_shared<ModelSnapshot>(ModelSnapshot{1});
    const auto retained = std::atomic_load_explicit(&active, std::memory_order_acquire);
    std::atomic<bool> valid{true};
    std::thread reader([&] {
        for (int i = 0; i < 10000; ++i) {
            const auto snapshot = std::atomic_load_explicit(&active, std::memory_order_acquire);
            if (!snapshot || snapshot->generation < 1 || snapshot->generation > 1000) {
                valid.store(false);
            }
        }
    });
    for (int generation = 2; generation <= 1000; ++generation) {
        std::shared_ptr<const ModelSnapshot> next =
            std::make_shared<ModelSnapshot>(ModelSnapshot{generation});
        std::atomic_store_explicit(&active, std::move(next), std::memory_order_release);
    }
    reader.join();
    CHECK(valid.load() && retained->generation == 1);
    CHECK(active->generation == 1000);  // No concurrent accesses after join.
    std::cout << "C++17 atomic shared snapshot publication and old-version retention passed\n";
}
