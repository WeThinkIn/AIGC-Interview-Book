class Solution:
    def profitableSchemes(self, n, minProfit, group, profit):
        mod = 10**9 + 7
        dp = [[0] * (minProfit + 1) for _ in range(n + 1)]
        for row in dp:
            row[0] = 1
        for cost, gain in zip(group, profit):
            for capacity in range(n, cost - 1, -1):
                row, prev = dp[capacity], dp[capacity - cost]
                for p in range(minProfit + 1):
                    row[p] = (row[p] + prev[max(0, p - gain)]) % mod
        return dp[n][minProfit]
