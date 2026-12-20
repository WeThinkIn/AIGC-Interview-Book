class Solution {
public:
    vector<string> generateParenthesis(int n) {
        vector<vector<string>> dp(n + 1);
        dp[0].push_back("");
        for (int size = 1; size <= n; size++) {
            for (int left = 0; left < size; left++) {
                for (const auto& a : dp[left]) {
                    string prefix = "(" + a + ")";
                    for (const auto& b : dp[size - 1 - left])
                        dp[size].push_back(prefix + b);
                }
            }
        }
        return std::move(dp[n]);
    }
};
