class Solution {
public:
    int maxSubArray(vector<int>& nums) {
        int best = nums[0], least = 0, prefix = 0;
        for (int x : nums) {
            prefix += x;
            best = max(best, prefix - least);
            least = min(least, prefix);
        }
        return best;
    }
};
