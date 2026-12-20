from operator import xor
from functools import reduce


class Solution:
    def singleNumber(self, nums):
        diff = reduce(xor, nums)
        mask = diff & -diff
        one = 0
        for x in nums:
            if x & mask:
                one ^= x
        return [one, one ^ diff]
