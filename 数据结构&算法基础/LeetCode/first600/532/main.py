from collections import Counter


class Solution:
    def findPairs(self, nums, k):
        if k == 0:
            return sum(v > 1 for v in Counter(nums).values())
        distinct = set(nums)
        return sum(x + k in distinct for x in distinct)
