from math import comb


class Solution:
    def keyboard(self, k, n):
        mod = 1000000007
        dp = [1] + [0] * n
        for i in range(1, 27):
            for size in range(min(n, i * k), 0, -1):
                dp[size] = (
                    sum(comb(size, c) * dp[size - c] for c in range(min(k, size) + 1))
                    % mod
                )
        return dp[n]
