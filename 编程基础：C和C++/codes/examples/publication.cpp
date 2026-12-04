#include <atomic>
#include <iostream>
#include <thread>

#include "check.hpp"

int main() {
    for (int repeat = 0; repeat < 100; ++repeat) {
        int payload = 0;
        int observed = 0;
        std::atomic<bool> ready{false};
        std::thread reader([&] {
            while (!ready.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            observed = payload;
        });
        payload = 42;
        ready.store(true, std::memory_order_release);
        reader.join();
        CHECK(observed == 42);
    }
    std::cout << "100 one-shot release/acquire publications passed\n";
}
