class Solution:
    def getMoneyAmount(self, n):
        dp = [[0] * (n + 2) for _ in range(n + 2)]
        for lo in range(n - 1, 0, -1):
            for hi in range(lo + 1, n + 1):
                best = hi + dp[lo][hi - 1]
                for x in range(lo, hi):
                    value = x + max(dp[lo][x - 1], dp[x + 1][hi])
                    if value < best:
                        best = value
                dp[lo][hi] = best
        return dp[1][n]
