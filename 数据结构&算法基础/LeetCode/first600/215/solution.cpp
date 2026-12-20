class Solution {
public:
    int findKthLargest(vector<int>& nums, int k) {
        auto pos = nums.end() - k;
        nth_element(nums.begin(), pos, nums.end());
        return *pos;
    }
};
