from functools import cache


class Solution:
    def findPaths(self, m, n, maxMove, startRow, startColumn):
        mod = 10**9 + 7

        @cache
        def paths(x, y, left):
            if x < 0 or x >= m or y < 0 or y >= n:
                return 1
            if left <= min(x, m - 1 - x, y, n - 1 - y):
                return 0
            rest = left - 1
            return (
                paths(x + 1, y, rest)
                + paths(x - 1, y, rest)
                + paths(x, y + 1, rest)
                + paths(x, y - 1, rest)
            ) % mod

        return paths(startRow, startColumn, maxMove)
