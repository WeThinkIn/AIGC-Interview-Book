class Solution {
    public int longestPalindromeSubseq(String s) {
        int n = s.length();
        int[] dp = new int[n];
        for (int i = n - 1; i >= 0; i--) {
            int diag = 0;
            dp[i] = 1;
            for (int j = i + 1; j < n; j++) {
                int old = dp[j];
                dp[j] = s.charAt(i) == s.charAt(j) ? diag + 2 : Math.max(dp[j], dp[j - 1]);
                diag = old;
            }
        }
        return dp[n - 1];
    }
}
