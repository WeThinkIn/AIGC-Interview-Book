from bisect import bisect_right


class Solution:
    def numDistinct(self, s, t):
        m, n = len(s), len(t)
        if m < n:
            return 0
        if n == m:
            return int(s == t)
        pos = {}
        for j, c in enumerate(t, 1):
            pos.setdefault(c, []).append(j)
        dp = [1] + [0] * n
        for i, c in enumerate(s, 1):
            indexes = pos.get(c)
            if not indexes:
                continue
            low = max(1, i - m + n)
            for k in range(bisect_right(indexes, i) - 1, -1, -1):
                j = indexes[k]
                if j < low:
                    break
                dp[j] += dp[j - 1]
        return dp[-1]
