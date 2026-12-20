class Solution {
    public int minDistance(String word1, String word2) {
        if (word1.length() < word2.length())
            return minDistance(word2, word1);
        int n = word2.length();
        int[] dp = new int[n + 1];
        for (int j = 0; j <= n; j++) dp[j] = j;
        for (int i = 1; i <= word1.length(); i++) {
            int diag = dp[0];
            dp[0] = i;
            for (int j = 1; j <= n; j++) {
                int up = dp[j];
                dp[j] = word1.charAt(i - 1) == word2.charAt(j - 1)
                    ? diag
                    : 1 + Math.min(diag, Math.min(dp[j - 1], up));
                diag = up;
            }
        }
        return dp[n];
    }
}
