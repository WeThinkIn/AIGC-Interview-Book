from math import lcm


class Solution:
    def nthMagicalNumber(self, n, a, b):
        step = lcm(a, b)
        lo, hi = 1, n * min(a, b)
        while lo < hi:
            x = (lo + hi) // 2
            if x // a + x // b - x // step >= n:
                hi = x
            else:
                lo = x + 1
        return lo % 1000000007
