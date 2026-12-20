class Solution {
public:
    int numDistinct(string s, string t) {
        int m = s.size(), n = t.size();
        if (m < n) return 0;
        vector<unsigned> dp(n + 1);
        dp[0] = 1;
        for (int i = 0; i < m; i++)
            for (int j = min(n, i + 1); j >= 1; j--)
                if (t[j - 1] == s[i]) dp[j] += dp[j - 1];
        return dp[n];
    }
};
