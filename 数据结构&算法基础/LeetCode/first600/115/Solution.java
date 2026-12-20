class Solution {
    public int numDistinct(String s, String t) {
        int m = s.length(), n = t.length();
        if (m < n)
            return 0;
        int[] dp = new int[n + 1];
        dp[0] = 1;
        for (int i = 0; i < m; i++)
            for (int j = Math.min(n, i + 1); j >= 1; j--)
                if (t.charAt(j - 1) == s.charAt(i))
                    dp[j] += dp[j - 1];
        return dp[n];
    }
}
