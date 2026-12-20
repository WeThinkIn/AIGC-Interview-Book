class Solution:
    def numDistinct(self, s, t):
        if len(s) < len(t):
            return 0
        positions = {}
        for j in range(len(t), 0, -1):
            positions.setdefault(t[j - 1], []).append(j)
        dp = [1] + [0] * len(t)
        for c in s:
            for j in positions.get(c, ()):
                dp[j] += dp[j - 1]
        return dp[-1]
