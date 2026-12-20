class Solution {
public:
    vector<vector<int>> threeSum(vector<int>& nums) {
        auto range = minmax_element(nums.begin(), nums.end());
        int lo = *range.first, hi = *range.second;
        vector<vector<int>> result;
        if (lo > 0 || hi < 0) return result;
        vector<unsigned short> freq(hi - lo + 1);
        for (int x : nums)
            ++freq[x - lo];
        vector<int> values;
        values.reserve(nums.size());
        for (int x = lo; x <= hi; ++x)
            if (freq[x - lo]) values.push_back(x);
        for (int i = 0; i < values.size() && values[i] <= 0; ++i) {
            int x = values[i];
            int start = lower_bound(values.begin() + i, values.end(), -x - hi) - values.begin();
            for (int j = start; j < values.size(); ++j) {
                int y = values[j], z = -x - y;
                if (y > z) break;
                if (freq[z - lo] && freq[y - lo] >= 1 + (x == y) + (y == z))
                    result.push_back({x, y, z});
            }
        }
        return result;
    }
};
