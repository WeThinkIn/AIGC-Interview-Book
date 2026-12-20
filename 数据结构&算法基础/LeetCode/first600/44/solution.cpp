class Solution {
public:
    bool isMatch(string s, string p) {
        int n = s.size(), m = p.size();
        vector<char> dp(m + 1);
        dp[0] = true;
        for (int j = 1; j <= m && p[j - 1] == '*'; j++) dp[j] = true;
        for (int i = 0; i < n; i++) {
            bool diag = dp[0];
            dp[0] = false;
            for (int j = 1; j <= m; j++) {
                bool old = dp[j];
                char c = p[j - 1];
                dp[j] = c == '*' ? (dp[j - 1] || old) : diag && (c == '?' || s[i] == c);
                diag = old;
            }
        }
        return dp[m];
    }
};
