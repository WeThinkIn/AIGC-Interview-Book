from math import lcm


class Solution:
    def nthUglyNumber(self, n, a, b, c):
        ab, ac, bc = lcm(a, b), lcm(a, c), lcm(b, c)
        abc = lcm(ab, c)
        lo, hi = 1, min(a, b, c) * n
        while lo < hi:
            m = (lo + hi) // 2
            total = m // a + m // b + m // c - m // ab - m // ac - m // bc + m // abc
            if total < n:
                lo = m + 1
            else:
                hi = m
        return lo
