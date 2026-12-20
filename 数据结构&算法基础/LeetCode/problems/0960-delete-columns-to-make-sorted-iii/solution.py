class Solution:
    def minDeletionSize(self, strs):
        cols = list(zip(*strs))
        dp = [1] * len(cols)
        for j, b in enumerate(cols):
            for i in range(j):
                if dp[i] >= dp[j] and all(x <= y for x, y in zip(cols[i], b)):
                    dp[j] = dp[i] + 1
        return len(cols) - max(dp)
