class Solution {
public:
    vector<int> searchRange(vector<int>& nums, int target) {
        auto p = lower_bound(nums.begin(), nums.end(), target);
        if (p == nums.end() || *p != target) return {-1, -1};
        auto q = upper_bound(p, nums.end(), target);
        return {int(p - nums.begin()), int(q - nums.begin() - 1)};
    }
};
