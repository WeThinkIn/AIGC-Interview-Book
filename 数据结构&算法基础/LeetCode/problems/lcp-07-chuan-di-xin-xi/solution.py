class Solution:
    def numWays(self, n, relation, k):
        dp = [1] + [0] * (n - 1)
        for _ in range(k):
            nxt = [0] * n
            for a, b in relation:
                nxt[b] += dp[a]
            dp = nxt
        return dp[-1]
