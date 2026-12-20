class Solution {
public:
    int maxCoins(vector<int>& nums) {
        int n = 2;
        vector<int> a{1};
        for (int x : nums)
            if (x > 0) {
                a.push_back(x);
                n++;
            }
        a.push_back(1);
        vector<vector<int>> dp(n, vector<int>(n));
        for (int l = n - 3; l >= 0; l--)
            for (int r = l + 2; r < n; r++) {
                int w = a[l] * a[r];
                for (int k = l + 1; k < r; k++)
                    dp[l][r] = max(dp[l][r], dp[l][k] + dp[k][r] + w * a[k]);
            }
        return dp[0][n - 1];
    }
};
