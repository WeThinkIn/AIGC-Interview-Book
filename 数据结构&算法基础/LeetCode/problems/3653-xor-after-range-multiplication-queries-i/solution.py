from functools import reduce
from operator import xor


class Solution:
    def xorAfterQueries(self, nums, queries):
        mod = 1_000_000_007
        for l, r, k, v in queries:
            for i in range(l, r + 1, k):
                nums[i] = nums[i] * v % mod
        return reduce(xor, nums)
