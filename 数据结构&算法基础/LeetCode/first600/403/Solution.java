class Solution {
    public boolean canCross(int[] stones) {
        int n = stones.length;
        if (stones[1] != 1) return false;
        boolean[][] dp = new boolean[n][n + 2];
        dp[0][0] = true;
        for (int i = 1; i < n; i++) {
            if (stones[i] - stones[i - 1] > i) return false;
            for (int j = i - 1; j >= 0; j--) {
                int k = stones[i] - stones[j];
                if (k > j + 1) break;
                if (dp[j][k - 1] || dp[j][k] || dp[j][k + 1]) {
                    if (i == n - 1) return true;
                    dp[i][k] = true;
                }
            }
        }
        return false;
    }
}
