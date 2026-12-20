from operator import xor
from functools import reduce


class Solution:
    def xorBeauty(self, nums):
        return reduce(xor, nums)
