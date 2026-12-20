from itertools import accumulate, islice
from math import prod
from operator import mul


class Solution:
    def productExceptSelf(self, nums):
        n = len(nums)
        zeros = nums.count(0)
        if zeros:
            out = [0] * n
            if zeros == 1:
                i = nums.index(0)
                out[i] = prod(islice(nums, i)) * prod(islice(nums, i + 1, None))
            return out
        out = list(islice(accumulate(nums, mul, initial=1), n))
        suffix = 1
        for i in range(n - 1, 0, -1):
            suffix *= nums[i]
            out[i - 1] *= suffix
        return out
