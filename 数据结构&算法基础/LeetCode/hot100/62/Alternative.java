class Solution {
    public int uniquePaths(int m, int n) {
        int cols = Math.min(m, n), rows = Math.max(m, n);
        int[] dp = new int[cols];
        Arrays.fill(dp, 1);
        for (int i = 1; i < rows; i++)
            for (int j = 1; j < cols; j++)
                dp[j] += dp[j - 1];
        return dp[cols - 1];
    }
}
