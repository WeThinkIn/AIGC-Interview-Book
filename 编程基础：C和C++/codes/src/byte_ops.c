#include "interview/byte_ops.h"

#include <limits.h>

_Static_assert(CHAR_BIT == 8, "These protocol examples require 8-bit bytes.");

bool size_mul_checked(size_t a, size_t b, size_t* result) {
    if (result == NULL || (b != 0 && a > SIZE_MAX / b)) {
        return false;
    }
    *result = a * b;
    return true;
}

bool copy_bytes_checked(void* destination, size_t capacity, const void* source, size_t count) {
    if (count > capacity) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    if (destination == NULL || source == NULL) {
        return false;
    }
    unsigned char* out = destination;
    const unsigned char* in = source;
    for (size_t i = 0; i < count; ++i) {
        out[i] = in[i];
    }
    return true;
}

bool move_bytes_within(unsigned char* buffer, size_t capacity, size_t destination, size_t source,
                       size_t count) {
    if (destination > capacity || source > capacity || count > capacity - destination ||
        count > capacity - source) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    if (buffer == NULL) {
        return false;
    }
    if (destination > source) {
        for (size_t i = count; i != 0; --i) {
            buffer[destination + i - 1] = buffer[source + i - 1];
        }
    } else {
        for (size_t i = 0; i < count; ++i) {
            buffer[destination + i] = buffer[source + i];
        }
    }
    return true;
}

bool read_be32(const unsigned char* bytes, size_t length, uint32_t* result) {
    if (bytes == NULL || result == NULL || length < 4) {
        return false;
    }
    *result = ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) | ((uint32_t)bytes[2] << 8) |
              (uint32_t)bytes[3];
    return true;
}

bool write_be32(unsigned char* bytes, size_t capacity, uint32_t value) {
    if (bytes == NULL || capacity < 4) {
        return false;
    }
    bytes[0] = (unsigned char)(value >> 24);
    bytes[1] = (unsigned char)(value >> 16);
    bytes[2] = (unsigned char)(value >> 8);
    bytes[3] = (unsigned char)value;
    return true;
}
