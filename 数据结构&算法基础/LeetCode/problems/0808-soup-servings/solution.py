from functools import cache


class Solution:
    def soupServings(self, n):
        units = (n + 24) // 25
        if units >= 600:
            return 1.0

        @cache
        def chance(a, b):
            if a <= 0:
                return 0.5 if b <= 0 else 1.0
            if b <= 0:
                return 0.0
            return (
                chance(a - 4, b)
                + chance(a - 3, b - 1)
                + chance(a - 2, b - 2)
                + chance(a - 1, b - 3)
            ) / 4

        return chance(units, units)
