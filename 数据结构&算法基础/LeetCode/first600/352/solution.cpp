class SummaryRanges {
    map<int, int> ranges;

public:
    void addNum(int x) {
        auto hi = ranges.upper_bound(x);
        int l = x, r = x;
        if (hi != ranges.begin()) {
            auto lo = prev(hi);
            if (lo->second >= x) return;
            if (lo->second == x - 1) l = lo->first;
        }
        if (hi != ranges.end() && hi->first == x + 1) {
            r = hi->second;
            ranges.erase(hi);
        }
        ranges[l] = r;
    }
    vector<vector<int>> getIntervals() {
        vector<vector<int>> out;
        for (auto [a, b] : ranges)
            out.push_back({a, b});
        return out;
    }
};
