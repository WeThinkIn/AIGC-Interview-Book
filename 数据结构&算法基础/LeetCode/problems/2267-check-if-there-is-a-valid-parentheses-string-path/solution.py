class Solution:
    def hasValidPath(self, grid):
        m, n = len(grid), len(grid[0])
        if (m + n) % 2 == 0 or grid[0][0] == ")" or grid[-1][-1] == "(":
            return False
        dp = [0] * (n + 1)
        dp[1] = 1
        for row in grid:
            for j, c in enumerate(row, 1):
                mask = dp[j] | dp[j - 1]
                dp[j] = mask << 1 if c == "(" else mask >> 1
        return bool(dp[n] & 1)
