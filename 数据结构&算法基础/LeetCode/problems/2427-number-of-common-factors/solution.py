from math import gcd, isqrt


class Solution:
    def commonFactors(self, a, b):
        g = gcd(a, b)
        r = isqrt(g)
        return 2 * sum(g % i == 0 for i in range(1, r + 1)) - (r * r == g)
