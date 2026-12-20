class Solution:
    def minDistance(self, word1, word2):
        if len(word1) < len(word2):
            word1, word2 = word2, word1
        dp = list(range(len(word2) + 1))
        for i, a in enumerate(word1, 1):
            diag, dp[0] = dp[0], i
            for j, b in enumerate(word2, 1):
                up = dp[j]
                dp[j] = diag if a == b else min(diag, up, dp[j - 1]) + 1
                diag = up
        return dp[-1]
