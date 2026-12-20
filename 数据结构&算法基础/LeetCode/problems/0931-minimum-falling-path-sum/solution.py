class Solution:
    def minFallingPathSum(self, matrix):
        n = len(matrix)
        dp = [float("inf")] + matrix[0] + [float("inf")]
        for row in matrix[1:]:
            dp = (
                [float("inf")]
                + [x + min(dp[i], dp[i + 1], dp[i + 2]) for i, x in enumerate(row)]
                + [float("inf")]
            )
        return min(dp)
