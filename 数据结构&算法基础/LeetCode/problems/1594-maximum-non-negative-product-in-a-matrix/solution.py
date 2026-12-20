class Solution:
    def maxProductPath(self, grid):
        n = len(grid[0])
        dp = [None] * n
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if not i and not j:
                    dp[j] = (v, v)
                    continue
                prev = []
                if i:
                    prev.extend(dp[j])
                if j:
                    prev.extend(dp[j - 1])
                a, b = min(prev) * v, max(prev) * v
                dp[j] = (a, b) if a <= b else (b, a)
        x = dp[-1][1]
        return x % 1000000007 if x >= 0 else -1
