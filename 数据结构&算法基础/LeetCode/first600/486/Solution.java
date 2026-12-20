class Solution {
    public boolean predictTheWinner(int[] nums) {
        int[] dp = nums.clone();
        for (int l = nums.length - 2; l >= 0; l--)
            for (int r = l + 1; r < nums.length; r++)
                dp[r] = Math.max(nums[l] - dp[r], nums[r] - dp[r - 1]);
        return dp[nums.length - 1] >= 0;
    }
}
