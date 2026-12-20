from math import gcd


class Solution:
    def isReachable(self, targetX, targetY):
        g = gcd(targetX, targetY)
        return g & (g - 1) == 0
