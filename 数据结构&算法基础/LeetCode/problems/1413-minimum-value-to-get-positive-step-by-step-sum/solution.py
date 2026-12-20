from itertools import accumulate


class Solution:
    def minStartValue(self, nums):
        return 1 - min(accumulate(nums, initial=0))
