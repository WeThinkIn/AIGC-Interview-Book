#include <iostream>
#include <memory>
#include <utility>
#include <vector>

#include "check.hpp"

struct Tracked {
    inline static int copies = 0;
    inline static int moves = 0;
    Tracked() = default;
    Tracked(const Tracked&) { ++copies; }
    Tracked(Tracked&&) noexcept { ++moves; }
};

template <class T>
Tracked forward_into_value(T&& value) {
    return Tracked(std::forward<T>(value));
}

int main() {
    auto owner = std::make_unique<int>(42);
    auto next = std::move(owner);
    CHECK(!owner && *next == 42);
    std::weak_ptr<int> observer;
    {
        auto shared = std::make_shared<int>(7);
        observer = shared;
        auto held = observer.lock();
        shared.reset();
        CHECK(held && *held == 7);
    }
    CHECK(!observer.lock());
    Tracked value;
    auto copy = forward_into_value(value);
    auto moved = forward_into_value(std::move(value));
    (void)copy;
    (void)moved;
    CHECK(Tracked::copies == 1 && Tracked::moves == 1);
    std::vector<int> data{1, 2, 3};
    const auto* original = data.data();
    std::vector<int> transferred(std::move(data));
    CHECK(transferred.data() == original && transferred.size() == 3);
    std::cout << "unique/shared/weak ownership and forwarding passed\n";
}
