from itertools import accumulate


class Solution:
    def maxValueOfCoins(self, piles, k):
        dp = [0] * (k + 1)
        available = 0
        for pile in piles:
            limit = min(k, available + len(pile))
            prefix = list(accumulate(pile[:k], initial=0))
            for j in range(limit, 0, -1):
                low = max(0, j - available)
                high = min(j, len(prefix) - 1)
                dp[j] = max(dp[j - x] + prefix[x] for x in range(low, high + 1))
            available = limit
        return dp[k]
