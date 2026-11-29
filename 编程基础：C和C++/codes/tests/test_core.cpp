#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "check.hpp"
#include "interview/lru_cache.hpp"
#include "interview/numeric.hpp"

class ReferenceLru {
public:
    explicit ReferenceLru(std::size_t capacity) : capacity_(capacity) {}

    std::optional<int> get(int key) {
        auto it = std::find_if(data_.begin(), data_.end(),
                               [key](const auto& entry) { return entry.first == key; });
        if (it == data_.end()) {
            return std::nullopt;
        }
        const auto entry = *it;
        data_.erase(it);
        data_.insert(data_.begin(), entry);
        return entry.second;
    }

    void put(int key, int value) {
        if (capacity_ == 0) {
            return;
        }
        const auto it = std::find_if(data_.begin(), data_.end(),
                                     [key](const auto& entry) { return entry.first == key; });
        if (it != data_.end()) {
            data_.erase(it);
        }
        data_.insert(data_.begin(), {key, value});
        if (data_.size() > capacity_) {
            data_.pop_back();
        }
    }

    std::size_t size() const { return data_.size(); }

private:
    std::size_t capacity_;
    std::vector<std::pair<int, int>> data_;
};

int main() {
    std::mt19937 rng(20261128);
    const std::size_t capacities[] = {0, 1, 2, 7, 64};
    std::size_t operations = 0;
    for (const auto capacity : capacities) {
        interview::LruCache actual(capacity);
        ReferenceLru expected(capacity);
        for (int i = 0; i < 20000; ++i) {
            const int key = static_cast<int>(rng() % 97) - 48;
            if (rng() % 3 == 0) {
                const int value = static_cast<int>(rng() % 100000) - 50000;
                CHECK(actual.put(key, value) == (capacity != 0));
                expected.put(key, value);
            } else {
                const auto* found = actual.get(key);
                const auto ref = expected.get(key);
                CHECK((found != nullptr) == ref.has_value());
                if (ref) {
                    CHECK(*found == *ref);
                }
            }
            CHECK(actual.size() == expected.size());
            CHECK(actual.valid());
            ++operations;
        }
    }
    interview::LruCache lru(2);
    CHECK(lru.put(1, -1) && lru.put(2, 20));
    CHECK(lru.get(1) != nullptr && *lru.get(1) == -1);
    CHECK(lru.put(3, 30) && lru.get(2) == nullptr);
    CHECK(lru.put(1, 10) && lru.size() == 2 && *lru.get(1) == 10);

    float zero[] = {0, 0};
    CHECK(!interview::normalize(zero, 2) && zero[0] == 0);
    CHECK(!interview::normalize(nullptr, 0));
    float invalid[] = {7, std::numeric_limits<float>::infinity()};
    CHECK(!interview::normalize(invalid, 2) && invalid[0] == 7);
    const float maximum = std::numeric_limits<float>::max();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const std::vector<std::vector<float>> vectors = {
        {3, 4}, {maximum, maximum}, {tiny, tiny}, {-3, 0, 4}};
    for (auto values : vectors) {
        CHECK(interview::normalize(values.data(), values.size()));
        double norm = 0;
        for (float v : values) {
            CHECK(std::isfinite(v));
            norm += static_cast<double>(v) * v;
        }
        CHECK(std::abs(norm - 1.0) < 2e-6);
    }
    std::cout << "LRU differential operations: " << operations
              << "; numeric boundary checks passed\n";
}
