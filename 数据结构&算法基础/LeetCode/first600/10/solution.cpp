class Solution {
public:
    bool isMatch(string s, string p) {
        int m = s.size(), n = p.size();
        vector<char> dp(n + 1);
        dp[0] = true;
        for (int j = 2; j <= n; j++)
            if (p[j - 1] == '*') dp[j] = dp[j - 2];
        for (int i = 1; i <= m; i++) {
            bool diag = dp[0];
            dp[0] = false;
            for (int j = 1; j <= n; j++) {
                bool old = dp[j];
                char c = p[j - 1];
                if (c == '*')
                    dp[j] = dp[j - 2] || (old && (p[j - 2] == '.' || p[j - 2] == s[i - 1]));
                else
                    dp[j] = diag && (c == '.' || c == s[i - 1]);
                diag = old;
            }
        }
        return dp[n];
    }
};
