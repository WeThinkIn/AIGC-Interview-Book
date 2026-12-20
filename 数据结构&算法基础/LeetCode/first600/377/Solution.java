class Solution {
    public int combinationSum4(int[] nums, int target) {
        int[] dp = new int[target + 1];
        dp[0] = 1;
        for (int i = 1; i <= target; i++) {
            long total = 0;
            for (int x : nums)
                if (x <= i) total += dp[i - x];
            dp[i] = (int) Math.min(total, Integer.MAX_VALUE);
        }
        return dp[target];
    }
}
