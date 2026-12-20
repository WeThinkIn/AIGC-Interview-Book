from itertools import accumulate


class Solution:
    def stoneGameVII(self, stones):
        n = len(stones)
        p = list(accumulate(stones, initial=0))
        dp = [0] * n
        for i in range(n - 2, -1, -1):
            for j in range(i + 1, n):
                dp[j] = max(p[j + 1] - p[i + 1] - dp[j], p[j] - p[i] - dp[j - 1])
        return dp[-1]
