class Solution {
public:
    int maxSubArray(vector<int>& nums) {
        int best = nums[0], end = 0;
        for (int x : nums) {
            end = x + max(0, end);
            best = max(best, end);
        }
        return best;
    }
};
