from math import isqrt


class Solution:
    def longestSquareStreak(self, nums):
        values = set(nums)
        best = 1
        for x in values:
            r = isqrt(x)
            if r * r == x and r in values:
                continue
            length = 1
            while x * x in values:
                x *= x
                length += 1
            best = max(best, length)
        return best if best > 1 else -1
