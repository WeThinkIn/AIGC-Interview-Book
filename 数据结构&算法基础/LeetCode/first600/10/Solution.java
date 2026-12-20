class Solution {
    public boolean isMatch(String s, String p) {
        int m = s.length(), n = p.length();
        boolean[] dp = new boolean[n + 1];
        dp[0] = true;
        for (int j = 2; j <= n; j++)
            if (p.charAt(j - 1) == '*')
                dp[j] = dp[j - 2];
        for (int i = 1; i <= m; i++) {
            boolean diag = dp[0];
            dp[0] = false;
            for (int j = 1; j <= n; j++) {
                boolean old = dp[j];
                char c = p.charAt(j - 1);
                if (c == '*')
                    dp[j] = dp[j - 2]
                        || (old
                            && (p.charAt(j - 2) == '.' || p.charAt(j - 2) == s.charAt(i - 1)));
                else
                    dp[j] = diag && (c == '.' || c == s.charAt(i - 1));
                diag = old;
            }
        }
        return dp[n];
    }
}
