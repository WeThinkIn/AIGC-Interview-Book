class Solution:
    def numFactoredBinaryTrees(self, arr):
        mod = 10**9 + 7
        dp = {}
        values = sorted(arr)
        for x in values:
            ways = 1
            for a in values:
                if a * a > x:
                    break
                b, r = divmod(x, a)
                if not r and b in dp:
                    ways += dp[a] * dp[b] * (1 if a == b else 2)
            dp[x] = ways % mod
        return sum(dp.values()) % mod
