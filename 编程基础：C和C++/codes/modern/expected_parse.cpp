#include <charconv>
#include <expected>
#include <iostream>
#include <string_view>
#include <system_error>

#include "check.hpp"

enum class ParseError { empty, invalid, range, trailing };

std::expected<int, ParseError> parse_integer(std::string_view text) {
    if (text.empty()) {
        return std::unexpected(ParseError::empty);
    }
    int value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error == std::errc::result_out_of_range) {
        return std::unexpected(ParseError::range);
    }
    if (error != std::errc{}) {
        return std::unexpected(ParseError::invalid);
    }
    if (end != text.data() + text.size()) {
        return std::unexpected(ParseError::trailing);
    }
    return value;
}

int main() {
    CHECK(parse_integer("42") == 42);
    CHECK(parse_integer("-7") == -7);
    CHECK(parse_integer("").error() == ParseError::empty);
    CHECK(parse_integer("abc").error() == ParseError::invalid);
    CHECK(parse_integer("2x").error() == ParseError::trailing);
    CHECK(parse_integer("999999999999999999999").error() == ParseError::range);
    std::cout << "C++23 expected parsing boundaries passed\n";
}
