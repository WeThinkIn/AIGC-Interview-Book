class Solution {
    public int numberOfArithmeticSlices(int[] nums) {
        int n = nums.length;
        Map<Long, Long>[] dp = new Map[n];
        long ans = 0;
        for (int i = 0; i < n; i++) {
            dp[i] = new HashMap<>();
            for (int j = 0; j < i; j++) {
                long d = (long) nums[i] - nums[j];
                long count = dp[j].getOrDefault(d, 0L);
                dp[i].put(d, dp[i].getOrDefault(d, 0L) + count + 1);
                ans += count;
            }
        }
        return (int) ans;
    }
}
