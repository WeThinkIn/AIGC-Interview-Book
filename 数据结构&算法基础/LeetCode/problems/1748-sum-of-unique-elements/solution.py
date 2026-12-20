from collections import Counter


class Solution:
    def sumOfUnique(self, nums):
        return sum(x for x, c in Counter(nums).items() if c == 1)
