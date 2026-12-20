class Solution {
    public int minDistance(String word1, String word2) {
        if (word1.length() < word2.length()) return minDistance(word2, word1);
        int m = word1.length(), n = word2.length();
        int[] dp = new int[n + 1];
        for (int i = 0; i < m; i++) {
            int prev = 0;
            for (int j = 1; j <= n; j++) {
                int old = dp[j];
                dp[j] =
                    word1.charAt(i) == word2.charAt(j - 1) ? prev + 1 : Math.max(dp[j], dp[j - 1]);
                prev = old;
            }
        }
        return m + n - 2 * dp[n];
    }
}
