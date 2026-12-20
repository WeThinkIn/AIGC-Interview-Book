class Solution:
    def waysToReachTarget(self, target, types):
        mod = 1000000007
        dp = [1] + [0] * target
        for count, mark in types:
            span = (count + 1) * mark
            for s in range(target, span - 1, -1):
                dp[s] -= dp[s - span]
            for s in range(mark, target + 1):
                dp[s] = (dp[s] + dp[s - mark]) % mod
        return dp[target]
