class Solution {
public:
    bool isRectangleCover(vector<vector<int>>& rectangles) {
        using Key = uint64_t;
        auto key = [](int x, int y) { return (uint64_t(uint32_t(x)) << 32) | uint32_t(y); };
        unordered_set<Key> odd;
        long long area = 0;
        int l = INT_MAX, b = INT_MAX, r = INT_MIN, t = INT_MIN;
        for (auto& v : rectangles) {
            l = min(l, v[0]);
            b = min(b, v[1]);
            r = max(r, v[2]);
            t = max(t, v[3]);
            area += 1LL * (v[2] - v[0]) * (v[3] - v[1]);
            for (int x : {v[0], v[2]})
                for (int y : {v[1], v[3]}) {
                    auto k = key(x, y);
                    if (!odd.insert(k).second) odd.erase(k);
                }
        }
        return area == 1LL * (r - l) * (t - b) && odd.size() == 4 && odd.count(key(l, b)) &&
               odd.count(key(l, t)) && odd.count(key(r, b)) && odd.count(key(r, t));
    }
};
