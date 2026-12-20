class Solution {
    public int coinChange(int[] coins, int amount) {
        int[] dp = new int[amount + 1];
        Arrays.fill(dp, amount + 1);
        dp[0] = 0;
        for (int c : coins)
            for (int v = c; v <= amount; v++) dp[v] = Math.min(dp[v], dp[v - c] + 1);
        return dp[amount] > amount ? -1 : dp[amount];
    }
}
