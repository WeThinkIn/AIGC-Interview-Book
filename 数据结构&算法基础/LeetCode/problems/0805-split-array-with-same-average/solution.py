from math import gcd


class Solution:
    def splitArraySameAverage(self, nums):
        n = len(nums)
        total = sum(nums)
        g = gcd(total, n)
        if g == 1:
            return False
        base = total // g
        step = n // g
        limit = n // 2
        sums = [1] + [0] * limit
        cap = (1 << (total // 2 + 1)) - 1
        for i, value in enumerate(nums, 1):
            for size in range(min(i, limit), 0, -1):
                sums[size] |= (sums[size - 1] << value) & cap
        for mult in range(1, g // 2 + 1):
            if (sums[mult * step] >> (mult * base)) & 1:
                return True
        return False
