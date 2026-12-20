from math import isqrt


class Solution:
    def checkPerfectNumber(self, num):
        if num < 2:
            return False
        total = 1
        for d in range(2, isqrt(num) + 1):
            if num % d == 0:
                total += d
                q = num // d
                if d != q:
                    total += q
                if total > num:
                    return False
        return total == num
