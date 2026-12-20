from itertools import accumulate


class NumArray:
    def __init__(self, nums):
        self.sums = list(accumulate(nums, initial=0))

    def sumRange(self, left, right):
        return self.sums[right + 1] - self.sums[left]
