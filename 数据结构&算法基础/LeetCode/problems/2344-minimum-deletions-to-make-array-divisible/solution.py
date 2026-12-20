from math import gcd


class Solution:
    def minOperations(self, nums, numsDivide):
        g = 0
        for x in numsDivide:
            g = gcd(g, x)
        best = min((x for x in nums if g % x == 0), default=None)
        if best is None:
            return -1
        return sum(x < best for x in nums)
