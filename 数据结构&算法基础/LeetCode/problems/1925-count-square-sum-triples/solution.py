from math import isqrt


class Solution:
    def countTriples(self, n):
        squares = {x * x for x in range(1, n + 1)}
        count = 0
        for a in range(1, n):
            aa = a * a
            for b in range(a + 1, isqrt(n * n - aa) + 1):
                count += aa + b * b in squares
        return 2 * count
