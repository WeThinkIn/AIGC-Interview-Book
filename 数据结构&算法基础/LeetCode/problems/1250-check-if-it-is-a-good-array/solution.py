from math import gcd


class Solution:
    def isGoodArray(self, nums):
        d = 0
        for x in nums:
            d = gcd(d, x)
            if d == 1:
                return True
        return False
