from itertools import accumulate


class NumArray:
    def __init__(self, nums):
        self.sums = list(accumulate(nums))
        self.sums.append(0)

    def sumRange(self, left, right):
        return self.sums[right] - self.sums[left - 1]
