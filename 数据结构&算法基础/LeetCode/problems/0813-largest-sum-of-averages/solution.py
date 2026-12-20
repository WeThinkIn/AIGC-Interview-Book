from itertools import accumulate


class Solution:
    def largestSumOfAverages(self, nums, k):
        n = len(nums)
        pref = list(accumulate(nums, initial=0))
        dp = [0] + [pref[i] / i for i in range(1, n + 1)]
        for parts in range(2, k + 1):
            for i in range(n, parts - 1, -1):
                dp[i] = max(
                    dp[j] + (pref[i] - pref[j]) / (i - j) for j in range(parts - 1, i)
                )
        return dp[n]
