class Solution:
    def minCost(self, n, cuts):
        pts = [0] + sorted(cuts) + [n]
        m = len(pts)
        dp = [[0] * m for _ in range(m)]
        opt = [[0] * m for _ in range(m)]
        for i in range(m - 1):
            opt[i][i + 1] = i + 1
        for w in range(2, m):
            for i in range(m - w):
                j = i + w
                l = max(i + 1, opt[i][j - 1])
                r = min(j - 1, opt[i + 1][j])
                val, k = min((dp[i][k] + dp[k][j], k) for k in range(l, r + 1))
                dp[i][j] = val + pts[j] - pts[i]
                opt[i][j] = k
        return dp[0][-1]
