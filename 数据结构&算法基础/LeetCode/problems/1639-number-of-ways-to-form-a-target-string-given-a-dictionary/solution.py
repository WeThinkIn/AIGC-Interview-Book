from collections import Counter


class Solution:
    def numWays(self, words, target):
        m = len(target)
        n = len(words[0])
        if m > n:
            return 0
        mod = 1000000007
        dp = [1] + [0] * m
        for i, column in enumerate(zip(*words)):
            freq = Counter(column)
            for j in range(min(i, m - 1), max(-1, m - n + i - 1), -1):
                dp[j + 1] = (dp[j + 1] + dp[j] * freq[target[j]]) % mod
        return dp[m]
