class Solution:
    def numberOfPaths(self, grid, k):
        mod = 1000000007
        m, n = len(grid), len(grid[0])
        if k == 1:
            from math import comb

            return comb(m + n - 2, m - 1) % mod
        if n > m:
            rows = zip(*grid)
            n = m
        else:
            rows = grid
        dp = [[0] * k for _ in range(n + 1)]
        dp[1][0] = 1
        for row in rows:
            for j, x in enumerate(row, 1):
                values = [(a + b) % mod for a, b in zip(dp[j - 1], dp[j])]
                r = x % k
                dp[j] = values[-r:] + values[:-r] if r else values
        return dp[n][0]
