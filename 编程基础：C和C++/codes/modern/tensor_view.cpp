#include <array>
#include <iostream>
#include <mdspan>

#include "check.hpp"

int main() {
    std::array<int, 6> owner{0, 1, 2, 3, 4, 5};
    std::mdspan<int, std::extents<std::size_t, 2, 3>, std::layout_right> rows(owner.data());
    std::mdspan<int, std::extents<std::size_t, 2, 3>, std::layout_left> columns(owner.data());
    CHECK((rows[1, 0] == 3));
    CHECK((columns[1, 0] == 1));
    CHECK((rows[1, 2] == 5 && columns[1, 2] == 5));
    std::cout << "C++23 mdspan row/column layout mapping passed\n";
}
