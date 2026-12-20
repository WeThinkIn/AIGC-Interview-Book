class Solution {
public:
    int longestPalindromeSubseq(string s) {
        int n = s.size();
        vector<int> dp(n);
        for (int i = n - 1; i >= 0; i--) {
            int diag = 0;
            dp[i] = 1;
            for (int j = i + 1; j < n; j++) {
                int old = dp[j];
                dp[j] = s[i] == s[j] ? diag + 2 : max(dp[j], dp[j - 1]);
                diag = old;
            }
        }
        return dp[n - 1];
    }
};
