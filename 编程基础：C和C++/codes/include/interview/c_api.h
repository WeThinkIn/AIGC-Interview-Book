#ifndef INTERVIEW_C_API_H
#define INTERVIEW_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define IB_CALL __cdecl
#if defined(IB_BUILD)
#define IB_EXPORT __declspec(dllexport)
#else
#define IB_EXPORT __declspec(dllimport)
#endif
#else
#define IB_CALL
#define IB_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ib_session ib_session;
typedef int32_t ib_status;
enum {
    IB_OK = 0,
    IB_INVALID_ARGUMENT = 1,
    IB_BUFFER_TOO_SMALL = 2,
    IB_OUT_OF_MEMORY = 3,
    IB_NUMERIC_RANGE = 4,
    IB_INTERNAL_ERROR = 5
};

/* Same-platform C ABI; version 1 is immutable. No C++ types cross the boundary.
 * Input/output ranges must be valid and disjoint when count > 0.
 * A session is immutable after creation; disjoint-output calls may run in parallel.
 * Destroy must wait for every call to finish. This sample is synchronous CPU-only.
 * run() leaves output unchanged on failure; zero length permits null buffers.
 * create() requires out != NULL and *out == NULL to prevent handle overwrite. */
typedef struct ib_api_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    ib_status(IB_CALL* create)(float scale, ib_session** out);
    void(IB_CALL* destroy)(ib_session* session);
    ib_status(IB_CALL* run)(const ib_session* session, const float* input, size_t count,
                            float* output, size_t capacity);
    const char*(IB_CALL* status_message)(ib_status status);
} ib_api_v1;

/* Returned table and message strings remain owned by the loaded library. */
IB_EXPORT const ib_api_v1* IB_CALL ib_get_api(uint32_t requested_version);

#ifdef __cplusplus
}
#endif

#endif
