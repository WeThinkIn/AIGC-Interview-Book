class Solution:
    def maxCoins(self, nums):
        a = [1] + [x for x in nums if x] + [1]
        n = len(a)
        dp = [[0] * n for _ in range(n)]
        for i in range(n - 3, -1, -1):
            row = dp[i]
            for j in range(i + 2, n):
                factor = a[i] * a[j]
                best = 0
                for k in range(i + 1, j):
                    coins = row[k] + dp[k][j] + factor * a[k]
                    if coins > best:
                        best = coins
                row[j] = best
        return dp[0][-1]
