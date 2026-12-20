class Solution:
    def maximalSquare(self, matrix):
        dp = [0] * (len(matrix[0]) + 1)
        best = 0
        for row in matrix:
            diag = 0
            for j, c in enumerate(row, 1):
                above = dp[j]
                if c == "1":
                    dp[j] = min(above, dp[j - 1], diag) + 1
                    if dp[j] > best:
                        best = dp[j]
                else:
                    dp[j] = 0
                diag = above
        return best * best
