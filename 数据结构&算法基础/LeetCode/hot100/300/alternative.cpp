class Solution {
public:
    int lengthOfLIS(vector<int>& nums) {
        int used = 0;
        for (int x : nums) {
            if (!used || x > nums[used - 1])
                nums[used++] = x;
            else
                *lower_bound(nums.begin(), nums.begin() + used, x) = x;
        }
        return used;
    }
};
