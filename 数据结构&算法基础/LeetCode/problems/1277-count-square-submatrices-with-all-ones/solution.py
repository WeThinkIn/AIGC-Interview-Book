class Solution:
    def countSquares(self, matrix):
        n = len(matrix[0])
        dp = [0] * (n + 1)
        total = 0
        for row in matrix:
            diag = 0
            for j, v in enumerate(row, 1):
                prev = dp[j]
                dp[j] = 1 + min(dp[j - 1], dp[j], diag) if v else 0
                total += dp[j]
                diag = prev
        return total
