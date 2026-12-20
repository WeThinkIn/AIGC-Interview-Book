from math import isqrt


class Solution:
    def isThree(self, n):
        p = isqrt(n)
        return p >= 2 and p * p == n and all(p % i for i in range(2, isqrt(p) + 1))
