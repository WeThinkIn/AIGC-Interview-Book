#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>

#include "check.hpp"

struct Trace {
    std::array<int, 8> events{};
    std::size_t count = 0;
    void add(int event) noexcept { events[count++] = event; }
};

struct Resource {
    Trace& trace;
    int id;
    Resource(Trace& log, int value) : trace(log), id(value) { trace.add(id); }
    ~Resource() noexcept { trace.add(-id); }
    Resource(const Resource&) = delete;
    Resource& operator=(const Resource&) = delete;
};

struct Session {
    Resource first;
    Resource second;
    explicit Session(Trace& log) : first(log, 1), second(log, 2) {
        throw std::runtime_error("setup failed after constructing both members");
    }
    ~Session() noexcept { first.trace.add(99); }
};

int main() {
    Trace trace;
    try {
        Session session(trace);
    } catch (const std::runtime_error&) {
        trace.add(3);
    }
    const std::array<int, 5> expected{1, 2, -2, -1, 3};
    CHECK(trace.count == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        CHECK(trace.events[i] == expected[i]);
    }
    std::cout << "members unwind in reverse order; failed complete object is not destroyed\n";
}
