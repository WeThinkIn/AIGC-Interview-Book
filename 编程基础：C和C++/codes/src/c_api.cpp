#include "interview/c_api.h"

#include <cmath>
#include <limits>
#include <new>

struct ib_session {
    float scale;
};

namespace {

ib_status IB_CALL create(float scale, ib_session** out) noexcept {
    if (out == nullptr || *out != nullptr || !std::isfinite(scale)) {
        return IB_INVALID_ARGUMENT;
    }
    try {
        *out = new ib_session{scale};
        return IB_OK;
    } catch (const std::bad_alloc&) {
        return IB_OUT_OF_MEMORY;
    } catch (...) {
        return IB_INTERNAL_ERROR;
    }
}

void IB_CALL destroy(ib_session* session) noexcept { delete session; }

ib_status IB_CALL run(const ib_session* session, const float* input, size_t count, float* output,
                      size_t capacity) noexcept {
    if (session == nullptr) {
        return IB_INVALID_ARGUMENT;
    }
    if (capacity < count) {
        return IB_BUFFER_TOO_SMALL;
    }
    if (count == 0) {
        return IB_OK;
    }
    if (input == nullptr || output == nullptr) {
        return IB_INVALID_ARGUMENT;
    }
    // Validate before writing to give callers an unchanged output on failure.
    for (size_t i = 0; i < count; ++i) {
        const double value = static_cast<double>(input[i]) * session->scale;
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) {
            return IB_NUMERIC_RANGE;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        output[i] = static_cast<float>(static_cast<double>(input[i]) * session->scale);
    }
    return IB_OK;
}

const char* IB_CALL status_message(ib_status status) noexcept {
    switch (status) {
        case IB_OK:
            return "ok";
        case IB_INVALID_ARGUMENT:
            return "invalid argument";
        case IB_BUFFER_TOO_SMALL:
            return "output capacity is too small";
        case IB_OUT_OF_MEMORY:
            return "allocation failed";
        case IB_NUMERIC_RANGE:
            return "non-finite or out-of-range numeric result";
        default:
            return "internal or unknown error";
    }
}

const ib_api_v1 api{1, sizeof(ib_api_v1), &create, &destroy, &run, &status_message};

}  // namespace

extern "C" IB_EXPORT const ib_api_v1* IB_CALL ib_get_api(uint32_t version) {
    return version == 1 ? &api : nullptr;
}
