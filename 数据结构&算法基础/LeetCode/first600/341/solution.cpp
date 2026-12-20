class NestedIterator {
    using It = vector<NestedInteger>::const_iterator;
    vector<pair<It, It>> levels;

public:
    NestedIterator(vector<NestedInteger>& input) {
        levels.emplace_back(input.begin(), input.end());
    }
    bool hasNext() {
        while (!levels.empty()) {
            auto& [it, end] = levels.back();
            if (it == end) {
                levels.pop_back();
                continue;
            }
            if (it->isInteger()) return true;
            const auto& sub = (it++)->getList();
            levels.emplace_back(sub.begin(), sub.end());
        }
        return false;
    }
    int next() {
        hasNext();
        return (levels.back().first++)->getInteger();
    }
};
