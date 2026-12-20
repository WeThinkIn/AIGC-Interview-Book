class Solution {
    public int change(int amount, int[] coins) {
        int[] dp = new int[amount + 1];
        dp[0] = 1;
        for (int x : coins)
            for (int j = x; j <= amount; j++)
                dp[j] = (int) Math.min((long) Integer.MAX_VALUE, (long) dp[j] + dp[j - x]);
        return dp[amount];
    }
}
