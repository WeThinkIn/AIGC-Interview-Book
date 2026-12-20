from functools import reduce
from operator import xor


class Solution:
    def xorGame(self, nums):
        return len(nums) % 2 == 0 or reduce(xor, nums) == 0
