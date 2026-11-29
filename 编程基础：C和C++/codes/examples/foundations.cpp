#include <array>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <string_view>
#include <type_traits>
#include <vector>

#include "check.hpp"

template <class T, std::size_t N>
constexpr std::size_t array_length(const T (&)[N]) noexcept {
    return N;
}

int main() {
    int values[4] = {1, 2, 3, 4};
    static_assert(std::is_same_v<decltype(values), int[4]>);
    static_assert(std::is_same_v<decltype(&values), int (*)[4]>);
    static_assert(sizeof(values) == 4 * sizeof(int));
    CHECK(array_length(values) == 4);
    CHECK(values + 1 == &values[1]);
    CHECK(&values + 1 != &values);
    char text[] = "abc";
    CHECK(sizeof(text) == 4 && std::strlen(text) == 3);
    const std::string_view slice(text, 2);
    CHECK(slice == "ab");  // slice.data() is not a two-letter C string.
    int x = 1;
    int& reference = x;
    reference = 7;
    CHECK(x == 7);
    int&& right_reference = 9;
    static_assert(std::is_lvalue_reference_v<decltype((right_reference))>);
    const std::vector<int> count_value(3, 7);
    const std::vector<int> elements{3, 7};
    CHECK(count_value.size() == 3 && elements.size() == 2);
    std::cout << "array types, initialization, views and value categories passed\n";
}
