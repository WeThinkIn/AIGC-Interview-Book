class Solution:
    def combinationSum4(self, nums, target):
        dp = [1] + [0] * target
        for value in range(1, target + 1):
            dp[value] = sum(dp[value - x] for x in nums if x <= value)
        return dp[target]
