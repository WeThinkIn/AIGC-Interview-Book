class Solution:
    def minSteps(self, n):
        steps = 0
        d = 2
        while d * d <= n:
            while n % d == 0:
                steps += d
                n //= d
            d += 1
        return steps + (n if n > 1 else 0)
