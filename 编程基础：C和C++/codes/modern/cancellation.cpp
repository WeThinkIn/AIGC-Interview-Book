#include <condition_variable>
#include <iostream>
#include <mutex>
#include <thread>

#include "check.hpp"

int main() {
    std::mutex mutex;
    std::condition_variable_any ready;
    bool observed_stop = false;
    {
        std::jthread worker([&](std::stop_token token) {
            std::unique_lock lock(mutex);
            const bool became_ready = ready.wait(lock, token, [] { return false; });
            observed_stop = !became_ready && token.stop_requested();
        });
        worker.request_stop();
    }  // join happens before reading observed_stop.
    CHECK(observed_stop);
    std::cout << "C++20 cooperative stop and join passed\n";
}
