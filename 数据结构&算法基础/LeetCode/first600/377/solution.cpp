class Solution {
public:
    int combinationSum4(vector<int>& nums, int target) {
        vector<int> dp(target + 1);
        dp[0] = 1;
        for (int i = 1; i <= target; i++) {
            long long total = 0;
            for (int x : nums)
                if (x <= i) total += dp[i - x];
            dp[i] = (int)min(total, (long long)INT_MAX);
        }
        return dp[target];
    }
};
