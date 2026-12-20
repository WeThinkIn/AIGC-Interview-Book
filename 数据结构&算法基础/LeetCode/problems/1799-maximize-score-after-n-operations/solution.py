from math import gcd
from functools import lru_cache


class Solution:
    def maxScore(self, nums):
        n = len(nums)
        pairs = [
            ((1 << i) | (1 << j), gcd(nums[i], nums[j]))
            for i in range(n)
            for j in range(i)
        ]

        @lru_cache(None)
        def best(mask):
            if not mask:
                return 0
            step = mask.bit_count() // 2
            return max(step * g + best(mask ^ p) for p, g in pairs if mask & p == p)

        return best((1 << n) - 1)
