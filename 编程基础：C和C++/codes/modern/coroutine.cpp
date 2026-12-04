#include <coroutine>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>

#include "check.hpp"

// A synchronous, single-consumer generator. This is not an executor or I/O API.
class IntGenerator {
public:
    struct promise_type {
        std::optional<int> current;
        std::exception_ptr error;
        IntGenerator get_return_object() {
            return IntGenerator(std::coroutine_handle<promise_type>::from_promise(*this));
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(int value) noexcept {
            current = value;
            return {};
        }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };

    IntGenerator(const IntGenerator&) = delete;
    IntGenerator& operator=(const IntGenerator&) = delete;
    IntGenerator(IntGenerator&& other) noexcept : handle_(std::exchange(other.handle_, {})) {}
    IntGenerator& operator=(IntGenerator&&) = delete;
    ~IntGenerator() {
        if (handle_) {
            handle_.destroy();
        }
    }
    bool next() {
        if (!handle_ || handle_.done()) {
            return false;
        }
        handle_.promise().current.reset();
        handle_.resume();
        if (handle_.promise().error) {
            std::rethrow_exception(handle_.promise().error);
        }
        return !handle_.done();
    }
    int value() const {
        if (!handle_ || !handle_.promise().current) {
            throw std::logic_error("call next() successfully before value()");
        }
        return *handle_.promise().current;
    }

private:
    explicit IntGenerator(std::coroutine_handle<promise_type> handle) : handle_(handle) {}
    std::coroutine_handle<promise_type> handle_;
};

struct LiveGuard {
    int& count;
    explicit LiveGuard(int& n) : count(n) { ++count; }
    ~LiveGuard() { --count; }
};

IntGenerator sequence(int count, int& live) {
    LiveGuard guard(live);
    for (int i = 0; i < count; ++i) {
        co_yield i;
    }
}

IntGenerator failing_sequence() {
    co_yield 1;
    throw std::runtime_error("generator failed");
}

int main() {
    int live = 0;
    {
        auto values = sequence(3, live);
        CHECK(live == 0);
        CHECK(values.next() && values.value() == 0 && live == 1);
        auto moved = std::move(values);
        CHECK(!values.next());
        CHECK(moved.next() && moved.value() == 1);
    }
    CHECK(live == 0);  // Destroying a suspended frame runs the local destructor.
    auto values = sequence(2, live);
    CHECK(values.next() && values.value() == 0);
    CHECK(values.next() && values.value() == 1);
    CHECK(!values.next() && live == 0);
    auto broken = failing_sequence();
    CHECK(broken.next() && broken.value() == 1);
    bool caught = false;
    try {
        broken.next();
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    std::cout << "coroutine suspension, frame destruction and exception propagation passed\n";
}
