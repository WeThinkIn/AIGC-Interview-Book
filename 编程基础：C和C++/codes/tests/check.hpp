#ifndef INTERVIEW_TEST_CHECK_HPP
#define INTERVIEW_TEST_CHECK_HPP

#include <stdexcept>
#include <string>

inline void check(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " +
                                 expression);
    }
}

// Unlike assert(), this contract remains active in optimized builds.
#define CHECK(expression) check(static_cast<bool>(expression), #expression, __FILE__, __LINE__)

#endif
