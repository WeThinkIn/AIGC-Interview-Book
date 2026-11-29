#ifndef INTERVIEW_BOUNDED_QUEUE_HPP
#define INTERVIEW_BOUNDED_QUEUE_HPP

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace interview {

// Fixed storage after construction; T's own operations may own other storage.
// close(): reject new pushes, wake all waiters, drain accepted items.
// The owner MUST join all accessing threads before destroying this queue.
template <class T>
class BoundedQueue final {
    static_assert(std::is_nothrow_move_constructible_v<T>);
    static_assert(std::is_nothrow_destructible_v<T>);

public:
    explicit BoundedQueue(std::size_t capacity) : slots_(capacity) {
        if (capacity == 0) {
            throw std::invalid_argument("queue capacity must be positive");
        }
    }

    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;

    // Pass-by-value transfers the argument before waiting. On false, that
    // argument is destroyed here; callers must not assume they retain it.
    bool push(T value) {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [this] { return closed_ || size_ < slots_.size(); });
        if (closed_) {
            return false;
        }
        slots_[tail_].emplace(std::move(value));
        tail_ = next(tail_);
        ++size_;
        lock.unlock();
        not_empty_.notify_one();
        return true;
    }

    [[nodiscard]] std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [this] { return closed_ || size_ != 0; });
        if (size_ == 0) {
            return std::nullopt;
        }
        std::optional<T> value(std::in_place, std::move(*slots_[head_]));
        slots_[head_].reset();
        head_ = next(head_);
        --size_;
        lock.unlock();
        not_full_.notify_one();
        return value;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

private:
    std::size_t next(std::size_t position) const noexcept {
        return position + 1 == slots_.size() ? 0 : position + 1;
    }

    std::vector<std::optional<T>> slots_;
    std::size_t head_ = 0;
    std::size_t tail_ = 0;
    std::size_t size_ = 0;
    bool closed_ = false;
    std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
};

}  // namespace interview

#endif
