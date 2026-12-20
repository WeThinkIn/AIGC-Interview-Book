class Solution:
    def numWays(self, steps, arrLen):
        mod = 10**9 + 7
        limit = min(arrLen, steps // 2 + 1)
        dp = [1] + [0] * limit
        for i in range(1, steps + 1):
            nxt = [0] * (limit + 1)
            for j in range(min(limit, i + 1, steps - i + 1)):
                nxt[j] = (dp[j - 1] + dp[j] + dp[j + 1]) % mod
            dp = nxt
        return dp[0]
