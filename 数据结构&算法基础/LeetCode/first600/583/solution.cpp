class Solution {
public:
    int minDistance(string word1, string word2) {
        if (word1.size() < word2.size()) word1.swap(word2);
        int m = word1.size(), n = word2.size();
        vector<int> dp(n + 1);
        for (char a : word1) {
            int prev = 0;
            for (int j = 1; j <= n; j++) {
                int old = dp[j];
                dp[j] = a == word2[j - 1] ? prev + 1 : max(dp[j], dp[j - 1]);
                prev = old;
            }
        }
        return m + n - 2 * dp[n];
    }
};
