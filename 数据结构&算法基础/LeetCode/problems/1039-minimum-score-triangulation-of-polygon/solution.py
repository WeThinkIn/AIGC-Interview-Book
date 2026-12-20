class Solution:
    def minScoreTriangulation(self, values):
        n = len(values)
        dp = [[0] * n for _ in values]
        for i in range(n - 3, -1, -1):
            for j in range(i + 2, n):
                factor = values[i] * values[j]
                dp[i][j] = min(
                    dp[i][k] + dp[k][j] + factor * values[k] for k in range(i + 1, j)
                )
        return dp[0][-1]
