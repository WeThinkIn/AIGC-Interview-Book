#include <cstddef>
#include <iostream>
#include <type_traits>

#include "check.hpp"

struct Record {
    char tag;
    int value;
    char flag;
};

int main() {
    static_assert(std::is_standard_layout_v<Record>);
    static_assert(sizeof(Record) % alignof(Record) == 0);
    static_assert(offsetof(Record, value) % alignof(int) == 0);
    CHECK(offsetof(Record, tag) < offsetof(Record, value));
    CHECK(offsetof(Record, value) < offsetof(Record, flag));
    std::cout << "Record size=" << sizeof(Record) << " alignment=" << alignof(Record)
              << " offsets=" << offsetof(Record, tag) << ',' << offsetof(Record, value) << ','
              << offsetof(Record, flag) << '\n';
    std::cout << "long double size=" << sizeof(long double) << " alignment=" << alignof(long double)
              << '\n';
}
