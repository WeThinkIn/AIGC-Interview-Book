class Solution {
    vector<vector<int>> rects;
    vector<long long> prefix;
    mt19937_64 rng{random_device{}()};

public:
    Solution(vector<vector<int>>& input) : rects(input) {
        long long s = 0;
        for (auto& r : rects) {
            s += 1LL * (r[2] - r[0] + 1) * (r[3] - r[1] + 1);
            prefix.push_back(s);
        }
    }
    vector<int> pick() {
        long long k = uniform_int_distribution<long long>(0, prefix.back() - 1)(rng);
        int i = upper_bound(prefix.begin(), prefix.end(), k) - prefix.begin();
        if (i) k -= prefix[i - 1];
        auto& r = rects[i];
        int w = r[2] - r[0] + 1;
        return {r[0] + (int)(k % w), r[1] + (int)(k / w)};
    }
};
