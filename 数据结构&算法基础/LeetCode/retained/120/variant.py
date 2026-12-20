class Solution:
    def minimumTotal(self, triangle):
        dp = triangle[-1].copy()
        for i in range(len(triangle) - 2, -1, -1):
            for j, x in enumerate(triangle[i]):
                a, b = dp[j], dp[j + 1]
                dp[j] = x + (a if a < b else b)
        return dp[0]
