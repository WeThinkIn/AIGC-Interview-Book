class Solution:
    def cherryPickup(self, grid):
        n = len(grid[0])
        dp = [[-1] * (n + 2) for _ in range(n + 2)]
        dp[1][n] = grid[0][0] + grid[0][-1]
        for step, row in enumerate(grid[1:], 1):
            new = [[-1] * (n + 2) for _ in range(n + 2)]
            for i in range(1, min(n, step + 1) + 1):
                upper, same, lower = dp[i - 1 : i + 2]
                for j in range(max(i, n - step), n + 1):
                    best = max(
                        upper[j - 1],
                        upper[j],
                        upper[j + 1],
                        same[j - 1],
                        same[j],
                        same[j + 1],
                        lower[j - 1],
                        lower[j],
                        lower[j + 1],
                    )
                    if best >= 0:
                        new[i][j] = best + row[i - 1] + (row[j - 1] if i != j else 0)
            dp = new
        return max(map(max, dp))
