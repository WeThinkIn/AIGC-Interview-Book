class Solution {
public:
    int getMoneyAmount(int n) {
        vector<vector<int>> dp(n + 2, vector<int>(n + 2));
        for (int l = n - 1; l >= 1; l--)
            for (int r = l + 1; r <= n; r++) {
                int best = INT_MAX;
                for (int x = l; x < r; x++)
                    best = min(best, x + max(dp[l][x - 1], dp[x + 1][r]));
                dp[l][r] = best;
            }
        return dp[1][n];
    }
};
