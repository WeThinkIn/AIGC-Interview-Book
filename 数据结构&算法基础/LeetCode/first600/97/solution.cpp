class Solution {
public:
    bool isInterleave(string s1, string s2, string s3) {
        if (s1.size() + s2.size() != s3.size()) return false;
        if (s1.size() < s2.size()) return isInterleave(s2, s1, s3);
        int n = s2.size();
        vector<char> dp(n + 1);
        dp[0] = true;
        for (int j = 1; j <= n; j++) dp[j] = dp[j - 1] && s2[j - 1] == s3[j - 1];
        for (int i = 1; i <= s1.size(); i++) {
            dp[0] = dp[0] && s1[i - 1] == s3[i - 1];
            for (int j = 1; j <= n; j++) {
                char c = s3[i + j - 1];
                dp[j] = (dp[j] && s1[i - 1] == c) || (dp[j - 1] && s2[j - 1] == c);
            }
        }
        return dp[n];
    }
};
