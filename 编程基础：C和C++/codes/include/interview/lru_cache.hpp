#ifndef INTERVIEW_LRU_CACHE_HPP
#define INTERVIEW_LRU_CACHE_HPP

#include <cstddef>
#include <limits>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace interview {

// Integer keys/values keep hashing, assignment and destruction nonthrowing.
// Single-threaded: callers must synchronize concurrent access.
class LruCache final {
public:
    explicit LruCache(std::size_t capacity) : capacity_(capacity) {
        if (capacity == std::numeric_limits<std::size_t>::max()) {
            throw std::length_error("LRU capacity cannot reserve a staging slot");
        }
        if (capacity != 0) {
            index_.reserve(capacity + 1);
        }
    }

    // Copying iterators would point into the wrong list; identity is explicit.
    LruCache(const LruCache&) = delete;
    LruCache& operator=(const LruCache&) = delete;
    LruCache(LruCache&&) = delete;
    LruCache& operator=(LruCache&&) = delete;

    [[nodiscard]] const int* get(int key) {
        const auto found = index_.find(key);
        if (found == index_.end()) {
            return nullptr;
        }
        entries_.splice(entries_.begin(), entries_, found->second);
        return &found->second->second;
    }

    // Returns false only for zero capacity. Allocation failure propagates.
    // New-key failure leaves the existing cache unchanged.
    bool put(int key, int value) {
        if (capacity_ == 0) {
            return false;
        }
        const auto found = index_.find(key);
        if (found != index_.end()) {
            found->second->second = value;
            entries_.splice(entries_.begin(), entries_, found->second);
            return true;
        }

        entries_.emplace_front(key, value);
        try {
            index_.emplace(key, entries_.begin());
        } catch (...) {
            entries_.pop_front();
            throw;
        }
        if (entries_.size() > capacity_) {
            index_.erase(entries_.back().first);
            entries_.pop_back();
        }
        return true;
    }

    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }

    // Linear diagnostic; never called on the measured production path.
    [[nodiscard]] bool valid() const {
        if (entries_.size() != index_.size() || entries_.size() > capacity_) {
            return false;
        }
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const auto found = index_.find(it->first);
            if (found == index_.end() || found->second != it) {
                return false;
            }
        }
        return true;
    }

private:
    using Entries = std::list<std::pair<int, int>>;
    std::size_t capacity_;
    Entries entries_;
    std::unordered_map<int, Entries::iterator> index_;
};

}  // namespace interview

#endif
