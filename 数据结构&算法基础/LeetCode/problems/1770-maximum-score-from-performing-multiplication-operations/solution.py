class Solution:
    def maximumScore(self, nums, multipliers):
        m = len(multipliers)
        dp = [0] * (m + 1)
        for i in range(m - 1, -1, -1):
            x = multipliers[i]
            for left in range(i + 1):
                dp[left] = max(
                    x * nums[left] + dp[left + 1], x * nums[left - i - 1] + dp[left]
                )
        return dp[0]
