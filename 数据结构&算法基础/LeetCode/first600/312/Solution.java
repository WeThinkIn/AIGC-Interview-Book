class Solution {
    public int maxCoins(int[] nums) {
        int n = 1;
        int[] a = new int[nums.length + 2];
        a[0] = 1;
        for (int x : nums)
            if (x > 0) a[n++] = x;
        a[n++] = 1;
        int[][] dp = new int[n][n];
        for (int l = n - 3; l >= 0; l--)
            for (int r = l + 2; r < n; r++) {
                int w = a[l] * a[r];
                for (int k = l + 1; k < r; k++)
                    dp[l][r] = Math.max(dp[l][r], dp[l][k] + dp[k][r] + w * a[k]);
            }
        return dp[0][n - 1];
    }
}
