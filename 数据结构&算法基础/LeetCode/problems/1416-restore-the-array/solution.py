class Solution:
    def numberOfArrays(self, s, k):
        mod = 1000000007
        bound = str(k)
        width = len(bound)
        n = len(s)
        dp = [0] * (n + 1)
        dp[0] = 1
        window = 0
        for i in range(1, n + 1):
            if s[i - 1] != "0":
                window += dp[i - 1]
            j = i - width
            if j >= 0 and s[j] != "0":
                window -= dp[j]
                dp[i] = (window + (dp[j] if s[j:i] <= bound else 0)) % mod
            else:
                dp[i] = window % mod
            window %= mod
        return dp[n]
