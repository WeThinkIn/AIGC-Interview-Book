class Solution:
    def numOfArrays(self, n, m, k):
        if not 1 <= k <= min(n, m):
            return 0
        mod = 1000000007
        dp = [[0] * (m + 1) for _ in range(k + 1)]
        dp[0][0] = 1
        for length in range(1, n + 1):
            for cost in range(min(length, k), 0, -1):
                row, prev = dp[cost], dp[cost - 1]
                pref = 0
                for v in range(1, m + 1):
                    pref += prev[v - 1]
                    row[v] = (row[v] * v + pref) % mod
            dp[0][0] = 0
        return sum(dp[k]) % mod
