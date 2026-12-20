from math import gcd


class Solution:
    def mirrorReflection(self, p, q):
        g = gcd(p, q)
        a, b = p // g, q // g
        if a % 2 == 0:
            return 2
        return b % 2
