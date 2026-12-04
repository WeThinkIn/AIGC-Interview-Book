#include <concepts>
#include <iostream>
#include <ranges>
#include <span>
#include <vector>

#include "check.hpp"
#include "interview/numeric.hpp"

template <std::integral T>
constexpr bool is_even(T value) noexcept {
    return value % 2 == 0;
}

int main() {
    std::vector<int> owner{1, 2, 3, 4, 5, 6};
    const auto view = owner | std::views::filter(is_even<int>) |
                      std::views::transform([](int x) { return x * x; });
    int sum = 0;
    // filter_view::begin can mutate its cache, so iterate a mutable view object.
    auto working_view = view;
    for (int value : working_view) {
        sum += value;
    }
    CHECK(sum == 56);
    float values[] = {3, 4};
    std::span<float> borrowed(values);
    CHECK(interview::normalize(borrowed.data(), borrowed.size()));
    CHECK(values[0] > 0.599f && values[0] < 0.601f);
    std::cout << "C++20 concepts, ranges and span passed\n";
}
