class Solution {
    public String encode(String s) {
        int n = s.length();
        if (n == 0) return "";
        String[][] dp = new String[n][n + 1];
        for (int len = 1; len <= n; len++)
            for (int i = 0; i + len <= n; i++) {
                int j = i + len;
                String best = s.substring(i, j);
                if (len > 4)
                    for (int d = 1; d < len; d++) {
                        if (dp[i][i + d].length() + dp[i + d][j].length() < best.length())
                            best = dp[i][i + d] + dp[i + d][j];
                        if (len % d != 0 || !s.regionMatches(i, s, i + d, len - d)) continue;
                        String alt = (len / d) + "[" + dp[i][i + d] + "]";
                        if (alt.length() < best.length()) best = alt;
                    }
                dp[i][j] = best;
            }
        return dp[0][n];
    }
}
