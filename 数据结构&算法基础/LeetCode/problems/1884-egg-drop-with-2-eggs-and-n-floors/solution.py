from math import isqrt


class Solution:
    def twoEggDrop(self, n):
        t = (isqrt(8 * n + 1) - 1) // 2
        return t + (t * (t + 1) < 2 * n)
