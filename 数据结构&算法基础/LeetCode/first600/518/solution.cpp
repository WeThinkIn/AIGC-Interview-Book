class Solution {
public:
    int change(int amount, vector<int>& coins) {
        vector<int> dp(amount + 1);
        dp[0] = 1;
        for (int x : coins)
            for (int j = x; j <= amount; j++)
                dp[j] = (int)min((long long)INT_MAX, (long long)dp[j] + dp[j - x]);
        return dp[amount];
    }
};
