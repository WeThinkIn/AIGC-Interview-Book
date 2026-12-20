from math import isqrt


class Solution:
    def numSquares(self, n):
        while n % 4 == 0:
            n //= 4
        hi = isqrt(n)
        if hi * hi == n:
            return 1
        if n % 8 == 7:
            return 4
        lo = 1
        while lo <= hi:
            s = lo * lo + hi * hi
            if s == n:
                return 2
            if s < n:
                lo += 1
            else:
                hi -= 1
        return 3
