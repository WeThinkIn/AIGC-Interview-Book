from math import isqrt


class Solution:
    def numSquares(self, n):
        def square(x):
            return isqrt(x) ** 2 == x

        if square(n):
            return 1
        # 勒让德三平方定理排除 4^a(8b+7)。
        while n % 4 == 0:
            n //= 4
        if n % 8 == 7:
            return 4
        for i in range(1, isqrt(n) + 1):
            if square(n - i * i):
                return 2
        return 3
