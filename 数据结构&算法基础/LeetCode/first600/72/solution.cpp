class Solution {
public:
    int minDistance(string word1, string word2) {
        if (word1.size() < word2.size()) return minDistance(word2, word1);
        int n = word2.size();
        vector<int> dp(n + 1);
        for (int j = 0; j <= n; j++) dp[j] = j;
        for (int i = 1; i <= word1.size(); i++) {
            int diag = dp[0];
            dp[0] = i;
            for (int j = 1; j <= n; j++) {
                int up = dp[j];
                dp[j] = word1[i - 1] == word2[j - 1] ? diag : 1 + min(diag, min(dp[j - 1], up));
                diag = up;
            }
        }
        return dp[n];
    }
};
