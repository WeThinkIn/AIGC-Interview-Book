class Solution {
public:
    int uniquePaths(int m, int n) {
        int cols = min(m, n), rows = max(m, n);
        vector<int> dp(cols, 1);
        for (int i = 1; i < rows; i++)
            for (int j = 1; j < cols; j++)
                dp[j] += dp[j - 1];
        return dp.back();
    }
};
