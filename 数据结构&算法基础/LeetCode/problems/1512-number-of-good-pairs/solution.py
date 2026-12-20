from collections import Counter


class Solution:
    def numIdenticalPairs(self, nums):
        return sum(f * (f - 1) // 2 for f in Counter(nums).values())
