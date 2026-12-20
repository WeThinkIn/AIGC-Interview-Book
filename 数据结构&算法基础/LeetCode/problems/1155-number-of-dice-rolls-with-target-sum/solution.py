class Solution:
    def numRollsToTarget(self, n, k, target):
        if target < n or target > n * k:
            return 0
        dp = [1] + [0] * target
        mod = 10**9 + 7
        for i in range(1, n + 1):
            row = [0] * (target + 1)
            total = 0
            for x in range(i, min(i * k, target) + 1):
                total += dp[x - 1]
                if x > k:
                    total -= dp[x - k - 1]
                row[x] = total % mod
            dp = row
        return dp[target]
