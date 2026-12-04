#include <math.h>
#include <stdio.h>

#include "interview/c_api.h"

#define REQUIRE(x)                                                \
    do {                                                          \
        if (!(x)) {                                               \
            fprintf(stderr, "C API failure line %d\n", __LINE__); \
            return 1;                                             \
        }                                                         \
    } while (0)

int main(void) {
    REQUIRE(ib_get_api(99) == NULL);
    const ib_api_v1* api = ib_get_api(1);
    REQUIRE(api != NULL && api->abi_version == 1 && api->struct_size >= sizeof(*api));
    ib_session* session = NULL;
    REQUIRE(api->create(NAN, &session) == IB_INVALID_ARGUMENT && session == NULL);
    REQUIRE(api->create(2.0f, &session) == IB_OK);
    REQUIRE(api->create(3.0f, &session) == IB_INVALID_ARGUMENT);
    const float input[] = {1, -2, 3};
    float output[] = {9, 9, 9};
    REQUIRE(api->run(session, input, 3, output, 2) == IB_BUFFER_TOO_SMALL);
    REQUIRE(output[0] == 9 && output[2] == 9);
    REQUIRE(api->run(session, input, 3, output, 3) == IB_OK);
    REQUIRE(output[0] == 2 && output[1] == -4 && output[2] == 6);
    const float invalid[] = {1, INFINITY, 3};
    REQUIRE(api->run(session, invalid, 3, output, 3) == IB_NUMERIC_RANGE);
    REQUIRE(output[0] == 2 && output[2] == 6);
    REQUIRE(api->run(session, NULL, 0, NULL, 0) == IB_OK);
    REQUIRE(api->run(NULL, input, 3, output, 3) == IB_INVALID_ARGUMENT);
    REQUIRE(api->status_message(IB_OK) != NULL);
    api->destroy(session);
    api->destroy(NULL);
    puts("C caller ABI, error and ownership checks passed");
    return 0;
}
