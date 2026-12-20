class Solution:
    def new21Game(self, n, k, maxPts):
        if k == 0 or n >= k - 1 + maxPts:
            return 1.0
        dp = [0.0] * k
        window = n - k + 1
        for i in range(k - 1, -1, -1):
            value = window / maxPts
            dp[i] = value
            j = i + maxPts
            window += value - (dp[j] if j < k else float(j <= n))
        return dp[0]
