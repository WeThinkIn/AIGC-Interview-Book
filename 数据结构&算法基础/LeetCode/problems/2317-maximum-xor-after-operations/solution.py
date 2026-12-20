from functools import reduce
from operator import or_


class Solution:
    def maximumXOR(self, nums):
        return reduce(or_, nums, 0)
