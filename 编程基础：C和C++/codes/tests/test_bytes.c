#include <limits.h>
#include <stdio.h>
#include <string.h>

#include "interview/byte_ops.h"

#define REQUIRE(expression)                                          \
    do {                                                             \
        if (!(expression)) {                                         \
            fprintf(stderr, "line %d: %s\n", __LINE__, #expression); \
            return 1;                                                \
        }                                                            \
    } while (0)

int main(void) {
    size_t result = 7;
    REQUIRE(size_mul_checked(0, SIZE_MAX, &result) && result == 0);
    REQUIRE(size_mul_checked(SIZE_MAX, 1, &result) && result == SIZE_MAX);
    REQUIRE(!size_mul_checked(SIZE_MAX, 2, &result) && result == SIZE_MAX);
    REQUIRE(!size_mul_checked(1, 1, NULL));
    REQUIRE(copy_bytes_checked(NULL, 0, NULL, 0));
    REQUIRE(!copy_bytes_checked(NULL, 1, NULL, 1));
    unsigned char input[40];
    unsigned char actual[40];
    unsigned char expected[40];
    for (size_t i = 0; i < sizeof(input); ++i) {
        input[i] = (unsigned char)(i * 7);
    }
    for (size_t n = 0; n <= sizeof(input); ++n) {
        memset(actual, 0xA5, sizeof(actual));
        memset(expected, 0xA5, sizeof(expected));
        memcpy(expected, input, n);
        REQUIRE(copy_bytes_checked(actual, sizeof(actual), input, n));
        REQUIRE(memcmp(actual, expected, sizeof(actual)) == 0);
        if (n > 0) {
            REQUIRE(!copy_bytes_checked(actual, n - 1, input, n));
            REQUIRE(memcmp(actual, expected, sizeof(actual)) == 0);
        }
    }
    size_t cases = 0;
    for (size_t capacity = 0; capacity <= 32; ++capacity) {
        for (size_t source = 0; source <= capacity + 1; ++source) {
            for (size_t destination = 0; destination <= capacity + 1; ++destination) {
                for (size_t count = 0; count <= capacity + 1; ++count) {
                    memcpy(actual, input, sizeof(actual));
                    memcpy(expected, input, sizeof(expected));
                    const bool valid = source <= capacity && destination <= capacity &&
                                       count <= capacity - source &&
                                       count <= capacity - destination;
                    if (valid) {
                        memmove(expected + destination, expected + source, count);
                    }
                    REQUIRE(move_bytes_within(actual, capacity, destination, source, count) ==
                            valid);
                    REQUIRE(memcmp(actual, expected, sizeof(actual)) == 0);
                    ++cases;
                }
            }
        }
    }
    REQUIRE(move_bytes_within(NULL, 0, 0, 0, 0));
    REQUIRE(!move_bytes_within(NULL, 1, 0, 0, 1));
    REQUIRE(!move_bytes_within(actual, 10, SIZE_MAX, 0, 1));
    const uint32_t values[] = {0, 1, 0x01020304, UINT32_MAX, 0x80000000};
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i) {
        uint32_t decoded = 17;
        REQUIRE(write_be32(actual, sizeof(actual), values[i]));
        REQUIRE(read_be32(actual, sizeof(actual), &decoded) && decoded == values[i]);
        REQUIRE(!read_be32(actual, 3, &decoded) && decoded == values[i]);
    }
    REQUIRE(write_be32(actual, 4, 0x01020304));
    REQUIRE(actual[0] == 1 && actual[1] == 2 && actual[2] == 3 && actual[3] == 4);
    REQUIRE(!read_be32(NULL, 4, NULL));
    REQUIRE(!write_be32(NULL, 4, 0));
    printf("byte operations: %zu overlap/bounds cases plus encoding and overflow checks\n", cases);
    return 0;
}
