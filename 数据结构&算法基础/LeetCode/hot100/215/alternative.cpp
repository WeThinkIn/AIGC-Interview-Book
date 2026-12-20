class Solution {
public:
    int findKthLargest(vector<int>& nums, int k) {
        auto ends = minmax_element(nums.begin(), nums.end());
        int lo = *ends.first, hi = *ends.second;
        vector<int> count(hi - lo + 1);
        for (int x : nums)
            ++count[x - lo];
        for (int x = hi; x >= lo; --x)
            if ((k -= count[x - lo]) <= 0) return x;
        return lo;
    }
};
