from math import isqrt


class Solution:
    def minimumBoxes(self, n):
        h = 0
        while (h + 1) * (h + 2) * (h + 3) <= 6 * n:
            h += 1
        rest = n - h * (h + 1) * (h + 2) // 6
        extra = (isqrt(8 * rest + 1) - 1) // 2
        if extra * (extra + 1) < 2 * rest:
            extra += 1
        return h * (h + 1) // 2 + extra
