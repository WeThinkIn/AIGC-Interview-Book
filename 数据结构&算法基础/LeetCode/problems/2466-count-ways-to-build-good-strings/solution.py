class Solution:
    def countGoodStrings(self, low, high, zero, one):
        mod = 1000000007
        dp = [0] * (high + 1)
        dp[0] = 1
        for i in range(1, high + 1):
            if i >= zero:
                dp[i] = dp[i - zero]
            if i >= one:
                dp[i] = (dp[i] + dp[i - one]) % mod
        return sum(dp[low:]) % mod
