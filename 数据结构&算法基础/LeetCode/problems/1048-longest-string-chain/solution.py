class Solution:
    def longestStrChain(self, words):
        dp = {}
        for w in sorted(words, key=len):
            dp[w] = 1 + max(dp.get(w[:i] + w[i + 1 :], 0) for i in range(len(w)))
        return max(dp.values())
