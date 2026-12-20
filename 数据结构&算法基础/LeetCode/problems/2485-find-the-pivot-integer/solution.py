from math import isqrt


class Solution:
    def pivotInteger(self, n):
        total = n * (n + 1) // 2
        x = isqrt(total)
        return x if x * x == total else -1
