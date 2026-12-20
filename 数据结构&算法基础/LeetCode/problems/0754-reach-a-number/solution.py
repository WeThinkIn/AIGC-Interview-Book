from math import isqrt


class Solution:
    def reachNumber(self, target):
        x = abs(target)
        k = (isqrt(8 * x + 1) - 1) // 2
        total = k * (k + 1) // 2
        if total < x:
            k += 1
            total += k
        if (total - x) % 2 == 0:
            return k
        return k + 1 if k % 2 == 0 else k + 2
