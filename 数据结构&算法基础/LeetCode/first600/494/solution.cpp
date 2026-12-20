class Solution {
public:
    int findTargetSumWays(vector<int>& nums, int target) {
        int sum = 0;
        for (int x : nums)
            sum += x;
        int diff = sum - abs(target);
        if (diff < 0 || diff % 2 != 0) return 0;
        int half = diff / 2;
        vector<int> dp(half + 1);
        dp[0] = 1;
        for (int x : nums)
            for (int j = half; j >= x; j--)
                dp[j] += dp[j - x];
        return dp[half];
    }
};
