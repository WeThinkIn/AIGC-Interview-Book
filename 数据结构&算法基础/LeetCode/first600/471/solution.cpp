class Solution {
public:
    string encode(string s) {
        int n = s.size();
        if (!n) return "";
        vector<vector<string>> dp(n, vector<string>(n + 1));
        for (int len = 1; len <= n; len++)
            for (int i = 0; i + len <= n; i++) {
                int j = i + len;
                string& best = dp[i][j];
                best = s.substr(i, len);
                if (len <= 4) continue;
                for (int d = 1; d < len; d++) {
                    if (dp[i][i + d].size() + dp[i + d][j].size() < best.size())
                        best = dp[i][i + d] + dp[i + d][j];
                    if (len % d || s.compare(i, len - d, s, i + d, len - d) != 0) continue;
                    string alt = to_string(len / d) + "[" + dp[i][i + d] + "]";
                    if (alt.size() < best.size()) best = move(alt);
                }
            }
        return dp[0][n];
    }
};
