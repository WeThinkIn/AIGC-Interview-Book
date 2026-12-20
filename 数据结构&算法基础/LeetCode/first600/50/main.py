from math import exp, log


class Solution:
    def myPow(self, x: float, n: int) -> float:
        if n == 0:
            return 1.0
        if x == 0:
            return 0.0
        if abs(n) >= 65536:
            magnitude = exp(n * log(abs(x)))
            return -magnitude if x < 0 and n & 1 else magnitude

        if n < 0:
            x, n = 1.0 / x, -n
        value = 1.0
        while n:
            if n & 1:
                value *= x
            n >>= 1
            if n:
                x *= x
        return value
