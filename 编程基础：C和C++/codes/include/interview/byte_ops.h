#ifndef INTERVIEW_BYTE_OPS_H
#define INTERVIEW_BYTE_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* True means success; on failure *result is unchanged. */
bool size_mul_checked(size_t a, size_t b, size_t* result);

/* The caller must supply valid, non-overlapping ranges for count > 0.
 * Capacity is checked; arbitrary pointer validity/overlap cannot be inferred.
 * For count == 0, null source and destination are accepted. */
bool copy_bytes_checked(void* destination, size_t capacity, const void* source, size_t count);

/* Both ranges belong to the SAME buffer. Overlap is supported. */
bool move_bytes_within(unsigned char* buffer, size_t capacity, size_t destination, size_t source,
                       size_t count);

bool read_be32(const unsigned char* bytes, size_t length, uint32_t* result);
bool write_be32(unsigned char* bytes, size_t capacity, uint32_t value);

#ifdef __cplusplus
}
#endif

#endif
