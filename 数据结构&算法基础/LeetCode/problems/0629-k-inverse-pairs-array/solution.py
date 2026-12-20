from itertools import accumulate


class Solution:
    def kInversePairs(self, n, k):
        mod = 1000000007
        limit = n * (n - 1) // 2
        if k > limit:
            return 0
        k = min(k, limit - k)
        dp = [1] + [0] * k
        for size in range(2, n + 1):
            prefix = list(accumulate(dp))
            dp = [x % mod for x in prefix[:size]]
            dp.extend((prefix[j] - prefix[j - size]) % mod for j in range(size, k + 1))
        return dp[k]
