class Solution:
    def maxSideLength(self, mat, threshold):
        m, n = len(mat), len(mat[0])
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        best = 0
        for i, row in enumerate(mat, 1):
            total = 0
            for j, x in enumerate(row, 1):
                total += x
                dp[i][j] = dp[i - 1][j] + total
                k = best + 1
                if (
                    i >= k
                    and j >= k
                    and dp[i][j] - dp[i - k][j] - dp[i][j - k] + dp[i - k][j - k]
                    <= threshold
                ):
                    best = k
        return best
