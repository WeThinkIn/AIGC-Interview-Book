from itertools import accumulate


class Solution:
    def mergeStones(self, stones, k):
        n = len(stones)
        if (n - 1) % (k - 1):
            return -1
        prefix = list(accumulate(stones, initial=0))
        dp = [[0] * n for _ in range(n)]
        for width in range(k, n + 1):
            for i in range(n - width + 1):
                j = i + width - 1
                score = min(dp[i][m] + dp[m + 1][j] for m in range(i, j, k - 1))
                if (width - 1) % (k - 1) == 0:
                    score += prefix[j + 1] - prefix[i]
                dp[i][j] = score
        return dp[0][-1]
