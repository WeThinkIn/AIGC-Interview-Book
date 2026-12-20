class Solution:
    def findTargetSumWays(self, nums, target):
        rest = sum(nums) - abs(target)
        if rest < 0 or rest % 2:
            return 0
        goal = rest // 2
        dp = [1] + [0] * goal
        for x in nums:
            for j in range(goal, x - 1, -1):
                dp[j] += dp[j - x]
        return dp[-1]
