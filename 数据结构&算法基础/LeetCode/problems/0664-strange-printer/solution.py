from itertools import groupby


class Solution:
    def strangePrinter(self, s):
        a = [c for c, _ in groupby(s)]
        n = len(a)
        dp = [[0] * n for _ in a]
        pos = {}
        for i in range(n - 1, -1, -1):
            same = pos.setdefault(a[i], [])
            dp[i][i] = 1
            for j in range(i + 1, n):
                best = 1 + dp[i + 1][j]
                for k in reversed(same):
                    if k > j:
                        break
                    cost = dp[i + 1][k - 1] + dp[k][j]
                    if cost < best:
                        best = cost
                dp[i][j] = best
            same.append(i)
        return dp[0][-1]
