class PeekingIterator : public Iterator {
    optional<int> pending;

public:
    PeekingIterator(const vector<int>& nums) : Iterator(nums) {}
    int peek() {
        if (!pending) pending = Iterator::next();
        return *pending;
    }
    int next() {
        if (!pending) return Iterator::next();
        int x = *pending;
        pending.reset();
        return x;
    }
    bool hasNext() const {
        return pending.has_value() || Iterator::hasNext();
    }
};
