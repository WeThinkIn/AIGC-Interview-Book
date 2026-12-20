class Solution:
    def combinationSum4(self, nums, target):
        parts = sorted(x for x in nums if x <= target)
        dp = [1] + [0] * target
        for total in range(1, target + 1):
            count = 0
            for x in parts:
                if x > total:
                    break
                count += dp[total - x]
            dp[total] = count
        return dp[target]
