class Solution:
    def cherryPickup(self, grid):
        n = len(grid)
        dp = [[-1] * n for _ in range(n)]
        dp[0][0] = grid[0][0]
        for t in range(1, 2 * n - 1):
            lo = max(0, t - n + 1)
            hi = min(n, t + 1)
            for i in range(hi - 1, lo - 1, -1):
                a = grid[i][t - i]
                for j in range(i, lo - 1, -1):
                    b = grid[j][t - j]
                    if a < 0 or b < 0:
                        dp[i][j] = -1
                        continue
                    best = dp[i][j]
                    if j:
                        best = max(best, dp[i][j - 1], dp[i - 1][j - 1])
                    if i > j:
                        best = max(best, dp[i - 1][j])
                    dp[i][j] = best + a + (b if i != j else 0) if best >= 0 else -1
        return max(0, dp[-1][-1])
