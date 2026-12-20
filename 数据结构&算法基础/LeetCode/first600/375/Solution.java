class Solution {
    public int getMoneyAmount(int n) {
        int[][] dp = new int[n + 2][n + 2];
        for (int l = n - 1; l >= 1; l--)
            for (int r = l + 1; r <= n; r++) {
                int best = Integer.MAX_VALUE;
                for (int x = l; x < r; x++)
                    best = Math.min(best, x + Math.max(dp[l][x - 1], dp[x + 1][r]));
                dp[l][r] = best;
            }
        return dp[1][n];
    }
}
