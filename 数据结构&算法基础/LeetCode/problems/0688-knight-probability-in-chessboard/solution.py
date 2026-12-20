from functools import cache


class Solution:
    def knightProbability(self, n, k, row, column):
        deltas = (
            (1, 2),
            (1, -2),
            (-1, 2),
            (-1, -2),
            (2, 1),
            (2, -1),
            (-2, 1),
            (-2, -1),
        )

        @cache
        def ways(x, y, left):
            if not left:
                return 1
            total = 0
            for dx, dy in deltas:
                a, b = x + dx, y + dy
                if 0 <= a < n and 0 <= b < n:
                    a, b = min(a, n - 1 - a), min(b, n - 1 - b)
                    total += ways(min(a, b), max(a, b), left - 1)
            return total

        return ways(row, column, k) / (8**k)
