from functools import lru_cache


class Solution:
    def getMaxGridHappiness(self, m, n, introvertsCount, extrovertsCount):
        if m < n:
            m, n = n, m
        size = 3**n
        high = size // 3
        impact = ((0, 0, 0), (0, -60, -10), (0, -10, 40))

        @lru_cache(None)
        def best(i, mask, a, b):
            if i == m * n or not (a or b):
                return 0
            top = mask // high
            left = mask % 3 if i % n else 0
            base = mask * 3 % size
            ans = best(i + 1, base, a, b)
            if a:
                ans = max(
                    ans,
                    120
                    + impact[1][top]
                    + impact[1][left]
                    + best(i + 1, base + 1, a - 1, b),
                )
            if b:
                ans = max(
                    ans,
                    40
                    + impact[2][top]
                    + impact[2][left]
                    + best(i + 1, base + 2, a, b - 1),
                )
            return ans

        return best(0, 0, introvertsCount, extrovertsCount)
