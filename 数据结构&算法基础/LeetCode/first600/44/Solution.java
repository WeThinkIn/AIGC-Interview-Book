class Solution {
    public boolean isMatch(String s, String p) {
        int n = s.length(), m = p.length();
        boolean[] dp = new boolean[m + 1];
        dp[0] = true;
        for (int j = 1; j <= m && p.charAt(j - 1) == '*'; j++) dp[j] = true;
        for (int i = 0; i < n; i++) {
            boolean diag = dp[0];
            dp[0] = false;
            for (int j = 1; j <= m; j++) {
                boolean old = dp[j];
                char c = p.charAt(j - 1);
                dp[j] = c == '*' ? (dp[j - 1] || old) : diag && (c == '?' || s.charAt(i) == c);
                diag = old;
            }
        }
        return dp[m];
    }
}
