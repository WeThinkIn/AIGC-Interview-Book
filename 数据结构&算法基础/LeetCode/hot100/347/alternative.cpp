class Solution {
public:
    vector<int> topKFrequent(vector<int>& nums, int k) {
        if (nums.empty()) return {};
        auto [lo, hi] = minmax_element(nums.begin(), nums.end());
        int offset = *lo;
        vector<int> count(*hi - offset + 1), keys;
        for (int v : nums)
            if (count[v - offset]++ == 0) keys.push_back(v);
        if (k < keys.size())
            nth_element(keys.begin(), keys.begin() + k, keys.end(),
                        [&](int a, int b) { return count[a - offset] > count[b - offset]; });
        keys.resize(k);
        return keys;
    }
};
