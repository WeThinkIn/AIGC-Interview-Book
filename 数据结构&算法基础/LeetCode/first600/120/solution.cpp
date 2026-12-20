class Solution {
public:
    int minimumTotal(vector<vector<int>>& triangle) {
        auto& dp = triangle.back();
        for (int i = int(triangle.size()) - 2; i >= 0; --i)
            for (int j = 0; j <= i; j++) dp[j] = triangle[i][j] + min(dp[j], dp[j + 1]);
        return dp[0];
    }
};
