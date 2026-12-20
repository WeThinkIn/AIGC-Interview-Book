class Solution {
public:
    bool predictTheWinner(vector<int>& nums) {
        vector<int> dp = nums;
        for (int l = (int)nums.size() - 2; l >= 0; l--)
            for (int r = l + 1; r < nums.size(); r++)
                dp[r] = max(nums[l] - dp[r], nums[r] - dp[r - 1]);
        return dp.back() >= 0;
    }
};
