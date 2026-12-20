class Solution:
    def maxPoints(self, points):
        dp = points[0].copy()
        for i in range(1, len(points)):
            row = points[i]
            for j in range(1, len(row)):
                if dp[j - 1] - 1 > dp[j]:
                    dp[j] = dp[j - 1] - 1
            for j in range(len(row) - 2, -1, -1):
                if dp[j + 1] - 1 > dp[j]:
                    dp[j] = dp[j + 1] - 1
            for j, x in enumerate(row):
                dp[j] += x
        return max(dp)
