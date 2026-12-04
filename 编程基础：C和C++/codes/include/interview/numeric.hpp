#ifndef INTERVIEW_NUMERIC_HPP
#define INTERVIEW_NUMERIC_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace interview {

// Finite, nonzero vectors only. Failure leaves the input unchanged.
// Scaling avoids overflow/underflow in the norm calculation for finite floats.
inline bool normalize(float* values, std::size_t count) noexcept {
    if (values == nullptr || count == 0) {
        return false;
    }
    double scale = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
        scale = std::max(scale, std::abs(static_cast<double>(values[i])));
    }
    if (scale == 0.0) {
        return false;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double scaled = static_cast<double>(values[i]) / scale;
        sum += scaled * scaled;
    }
    const double inverse_norm = 1.0 / std::sqrt(sum);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>((static_cast<double>(values[i]) / scale) * inverse_norm);
    }
    return true;
}

}  // namespace interview

#endif
