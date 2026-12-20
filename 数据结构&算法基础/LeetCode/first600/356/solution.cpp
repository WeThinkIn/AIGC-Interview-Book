class Solution {
public:
    bool isReflected(vector<vector<int>>& points) {
        if (points.empty()) return true;
        auto code = [](int a, int b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); };
        unordered_set<uint64_t> seen;
        int lo = INT_MAX, hi = INT_MIN;
        for (auto& p : points) {
            lo = min(lo, p[0]);
            hi = max(hi, p[0]);
            seen.insert(code(p[0], p[1]));
        }
        for (auto& p : points)
            if (!seen.count(code(lo + hi - p[0], p[1]))) return false;
        return true;
    }
};
